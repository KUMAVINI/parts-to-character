# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""The local vision model (Qwen4-35B-A3B): choose Basalt, Strata or llama.cpp, install it, start and stop it.

    python engines.py status                              this computer, what is found, what is recommended
    python engines.py install llama.cpp                   the engine and a model that fits (asks before downloading)
    python engines.py install basalt --pack 2.750bpw-12GB
    python engines.py use D:\\my-engines                   also look in this folder for engines and models
    python engines.py start [basalt|strata|llama.cpp]
    python engines.py stop

Nothing is chosen for one particular computer: graphics card, memory and free space are read each time. Engines come from
their projects' own releases, models from Hugging Face; every file is checked against its published SHA-256. Only the
standard library is used. A server that already runs elsewhere works too: set QWEN_URL (and QWEN_MODEL)."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS = Path(os.environ.get("STUDIO_SETTINGS") or HERE / "settings.json")
WIN, MAC = sys.platform == "win32", sys.platform == "darwin"
ARM = platform.machine().lower() in ("arm64", "aarch64")
GB = 2 ** 30
CONTEXT = 32768
NO_WINDOW = {"creationflags": 0x08000000} if WIN else {}
EXE = ".exe" if WIN else ""

GGUF = ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "Apache-2.0")
STQ = ("florian862-art/Qwen4-35B-A3B-STQ-Basalt", "91bb6f10b43a20f6213676041b0e9dcf84c738d4", "Apache-2.0")
# vram: GB of graphics memory the pack is meant for; gb: size on disk in GiB, everything it needs included
ENGINES = {
    "basalt": {
        "title": "Basalt", "home": "https://github.com/jesdga95/basalt", "license": "MIT",
        "about": "NVIDIA Blackwell(RTX 50 시리즈) 전용",
        "packs": {f"{n}": {"vram": v, "gb": g, "hf": STQ, "files": [f"Qwen4-35B-A3B-STQ-{n}.basalt"]} for n, v, g in (
            ("2.000bpw-6GB-8GB", 6, 22.8), ("2.500bpw-8GB", 8, 24.7), ("2.750bpw-12GB", 12, 25.6), ("3.000bpw-16GB", 16, 26.6), ("4.000bpw-24GB", 24, 30.3))}},
    "strata": {
        "title": "Strata", "home": "https://github.com/Niko1221/Strata", "license": "MIT",
        "about": "NVIDIA·AMD·Intel·Apple, 그래픽 메모리 12GB 이상 권장",
        "packs": {"compact": {"vram": 12, "gb": 28.1}, "balanced": {"vram": 24, "gb": 35.1}, "ultra": {"vram": 32, "gb": 47.2}}},
    "llama.cpp": {
        "title": "llama.cpp", "home": "https://github.com/ggml-org/llama.cpp", "license": "MIT",
        "about": "거의 모든 PC (그래픽카드가 없어도 느리게 동작)",
        "packs": {n: {"vram": v, "gb": g, "hf": GGUF, "files": [f"{n}/Qwen4-35B-A3B-{n}-0000{i}-of-00002.gguf" for i in (1, 2)] + ["mmproj-F16.gguf"]} for n, v, g in (
            ("UD-IQ1_S", 0, 20.6), ("UD-IQ2_XXS", 6, 22.6), ("UD-IQ2_M", 8, 25.6), ("UD-IQ3_XXS", 12, 27.6), ("UD-Q3_K_XL", 16, 29.6), ("UD-Q4_K_XL", 24, 34.6))}},
}


# ---------------------------------------------------------------- settings
def settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text("utf8"))
    except (OSError, ValueError):
        return {}


def save(**k) -> dict:
    s = {**settings(), **k}; tmp = SETTINGS.with_suffix(".tmp"); tmp.write_text(json.dumps(s, indent=1, ensure_ascii=False), "utf8"); os.replace(tmp, SETTINGS)
    return s


def home() -> Path:
    """Where this program puts engines and models."""
    return Path(os.environ.get("STUDIO_ENGINES") or settings().get("home") or HERE / "engines")


# ---------------------------------------------------------------- this computer
def run(cmd, timeout=30, **k) -> tuple[int, str]:
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout, **NO_WINDOW, **k)
        return p.returncode, (p.stdout + p.stderr).decode("utf8", "replace")
    except (OSError, subprocess.TimeoutExpired) as err:
        return -1, str(err)


def _ram() -> float:
    if WIN:
        class M(ctypes.Structure):
            _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(f"f{i}", ctypes.c_uint64) for i in range(7)]
        m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.f0 / GB
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB


def _other_gpus() -> list[dict]:
    """Cards nvidia-smi does not know."""
    out = []
    if WIN:
        import winreg
        root = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        for i in range(16):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{root}\{i:04d}") as k:
                    name = winreg.QueryValueEx(k, "DriverDesc")[0]; b = winreg.QueryValueEx(k, "HardwareInformation.qwMemorySize")[0]
                    out.append({"name": name, "vram": round(int(b) / GB, 1)})
            except (OSError, ValueError, TypeError):
                continue
    elif MAC:
        if ARM: out.append({"name": "Apple Silicon", "vram": round(_ram() * .7, 1)})            # shared with the system
    else:
        for p in Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_total"):
            out.append({"name": "AMD GPU", "vram": round(int(p.read_text()) / GB, 1)})
    return [g for g in out if g["vram"] >= 1]


_pc = None


def computer(fresh=False) -> dict:
    global _pc
    if _pc is None or fresh:
        code, t = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"], 15); cards = []
        for l in t.splitlines() if code == 0 else []:
            q = [x.strip() for x in l.split(",")]
            try: cards.append({"name": q[0], "vram": round(float(q[1]) / 1024, 1), "driver": q[2], "cuda": float(q[3]), "nvidia": True})
            except (IndexError, ValueError): pass
        _pc = {"os": "Windows" if WIN else "macOS" if MAC else "Linux", "arm": ARM, "ram": round(_ram(), 1),
               "gpu": max(cards or _other_gpus(), key=lambda g: g["vram"], default=None)}
    return _pc


def why_not(engine: str) -> str:
    """Empty, or the reason this engine cannot run here."""
    pc = computer(); g = pc["gpu"] or {}
    if engine == "basalt":
        if MAC: return "macOS는 지원하지 않아요."
        if g.get("cuda", 0) < 12: return "NVIDIA Blackwell 그래픽카드(RTX 50 시리즈 등)가 필요해요."
        if int(g["driver"].split(".")[0]) < 580: return f"NVIDIA 드라이버 580 이상이 필요해요 (지금 {g['driver']})."
    if engine == "strata":
        if MAC and not ARM: return "Apple Silicon Mac이 필요해요."
        if not g: return "그래픽카드를 찾지 못했어요."
        if WIN and ARM: return "Windows ARM용 배포 파일이 없어요."
    return ""


def recommend(engine: str) -> str:
    """The largest pack meant for this much graphics memory that also fits into graphics memory + RAM."""
    pc = computer(); v = (pc["gpu"] or {}).get("vram", 0); packs = ENGINES[engine]["packs"]; best = next(iter(packs))
    for n, p in packs.items():
        if p["vram"] <= v + .8 and (engine != "llama.cpp" or p["gb"] <= v + pc["ram"] - 6):
            best = n
    return best


def recommended_engine() -> str:
    """What needs least of the user: Basalt where the card can run it, else llama.cpp."""
    return "basalt" if not why_not("basalt") else "llama.cpp"


# ---------------------------------------------------------------- what is there already
def _walk(root: Path, depth: int):
    """Files below root, not deeper than depth; big foreign trees are left out."""
    try:
        for e in os.scandir(root):
            try:
                if e.is_file(): yield Path(e.path)
                elif depth and e.is_dir(follow_symlinks=False) and e.name not in ("node_modules", ".venv", ".git", "python", "site-packages", "$RECYCLE.BIN", "System Volume Information"):
                    yield from _walk(Path(e.path), depth - 1)
            except OSError: continue
    except OSError:
        return


def _strata_home() -> Path | None:
    for p in (os.environ.get("LOCALAPPDATA") and Path(os.environ["LOCALAPPDATA"]) / "Strata", Path.home() / ".local/share/strata", Path.home() / ".local/share/Strata", Path.home() / "Library/Application Support/Strata"):
        if p and p.exists(): return p
    return None


def _number(p: Path):
    """Version numbers in a path, to prefer the newest."""
    m = re.findall(r"(?:v|b|-)(\d+(?:\.\d+)*)", str(p)); return [int(x) for x in m[-1].split(".")] if m else [0]


_found, _found_at = None, 0.0


def find(fresh=False) -> dict:
    """{engine: {exe, packs: {name: {files}}}}: own folder first, then the folders the user named, usual places and PATH."""
    global _found, _found_at
    if _found is not None and not fresh and time.time() - _found_at < 20:
        return _found
    exe = {e: [] for e in ENGINES}; packs = {e: {} for e in ENGINES}
    roots = [home(), *(Path(p) for p in settings().get("folders", []))]; sh = _strata_home()
    if sh: roots.append(sh)
    for rank, r in enumerate(roots):
        for p in _walk(r, 6):
            n = p.name.lower()
            if n == "basalt" + EXE and p.parent.name == "bin": exe["basalt"].append((rank, p))
            elif n == ("strata.cmd" if WIN else "strata") and p.parent.name == "bin" and (p.parents[1] / "strata.py").exists(): exe["strata"].append((rank, p))
            elif n == "llama-server" + EXE: exe["llama.cpp"].append((rank, p))
            elif "qwen4" in n and p.suffix == ".basalt": packs["basalt"].setdefault(_pack_name(p), {"files": [str(p)]})
            elif "qwen4" in n and p.suffix == ".gguf" and "mmproj" not in n and "ple" not in n and "mtp" not in n:
                m = re.search(r"-(\d+)-of-(\d+)\.gguf$", n)
                if m and int(m[1]) != 1: continue
                if m and not all((p.parent / re.sub(r"-\d+-of-", f"-{i:05d}-of-", p.name)).exists() for i in range(1, int(m[2]) + 1)): continue
                eye = next((q for d in (p.parent, p.parent.parent) for q in sorted(d.glob("*mmproj*.gguf"))), None)
                if eye: packs["llama.cpp"].setdefault(_pack_name(p), {"files": [str(p), str(eye)]})
            elif n.startswith("qwen4-35b-a3b-") and p.suffix == ".strata":
                m = re.match(r"qwen4-35b-a3b-(compact|balanced|ultra)\b", n)
                if m: packs["strata"].setdefault(m[1], {"files": [str(p)]})
    for e, n in (("basalt", "basalt"), ("strata", "strata"), ("llama.cpp", "llama-server")):
        w = shutil.which(n)
        if w: exe[e].append((99, Path(w)))
    out = {}; cuda = bool((computer()["gpu"] or {}).get("nvidia"))
    slow = lambda p: cuda and p.name.startswith("llama-server") and not any(p.parent.glob("*ggml-cuda*"))   # a build that cannot use the card
    for e in ENGINES:
        best = sorted(exe[e], key=lambda t: (slow(t[1]), t[0], [-x for x in _number(t[1])]))
        out[e] = {"exe": str(best[0][1]) if best else None, "packs": packs[e]}
    _found, _found_at = out, time.time()
    return out


def _pack_name(p: Path) -> str:
    n = p.stem
    for e in ENGINES.values():
        for k in e["packs"]:
            if k in n: return k
    return re.sub(r"-\d+-of-\d+$", "", n)


# ---------------------------------------------------------------- downloads
class Cancelled(Exception):
    pass


def tr(text: str) -> str:
    """Messages are written in Korean; the terminal shows English anywhere else (same list as the page, web/en.json)."""
    import locale
    if (os.environ.get("STUDIO_LANG") or locale.getlocale()[0] or "").lower().startswith("ko") or not re.search("[가-힣]", text): return text
    for a, b in json.loads((HERE / "web" / "en.json").read_text("utf8")):
        m = re.fullmatch(re.sub(r"\\\{\d\\\}", "(.*?)", re.escape(a)), text, re.S)
        if m: return re.sub(r"\{(\d)\}", lambda i: tr(m[int(i[1]) + 1]), b)
    return text


class Job:
    """One installation at a time, with its progress."""

    def __init__(self):
        self.lock = threading.Lock(); self.stop = threading.Event(); self.clear()

    def clear(self):
        self.step, self.done, self.total, self.error, self.running, self.log = "", 0, 0, "", False, []

    def say(self, text, total=0):
        self.step, self.done, self.total = text, 0, total; self.log = [*self.log[-60:], text]; print("[engines]", tr(text), flush=True)

    def json(self):
        return {"running": self.running, "step": self.step, "done": self.done, "total": self.total, "error": self.error, "log": self.log[-12:]}


job = Job()


def _open(url, headers=None, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "character-studio", **(headers or {})}), timeout=timeout)


def _get(url):
    with _open(url) as r: return json.loads(r.read())


def download(url: str, to: Path, size: int, sha: str):
    """Resumes a broken download; the file only gets its name once size and SHA-256 agree."""
    if to.exists() and to.stat().st_size == size: return
    to.parent.mkdir(parents=True, exist_ok=True); part = to.with_name(to.name + ".part"); fails = 0; job.say(f"받는 중: {to.name}", size)
    while (have := part.stat().st_size if part.exists() else 0) < size:
        if job.stop.is_set(): raise Cancelled
        try:
            with _open(url, {"Range": f"bytes={have}-"} if have else {}) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                job.done = f.tell()
                while b := r.read(1 << 20):
                    f.write(b); job.done += len(b)
                    if job.stop.is_set(): raise Cancelled
                    if job.done > size: raise RuntimeError(f"{to.name}: 알려진 크기보다 커요.")
            fails = fails + 1 if part.stat().st_size <= have else 0
        except urllib.error.HTTPError as err:
            if err.code < 500 and err.code != 429: raise RuntimeError(f"{to.name}: HTTP {err.code}")
            fails += 1
        except OSError as err:                                                 # connection lost: go on from here
            fails += 1; print("[engines]", err, flush=True)
        if fails > 8: raise RuntimeError(f"{to.name}: 연결이 계속 끊겨요. 다시 누르면 이어서 받아요.")
        if fails: time.sleep(min(30, 2 ** fails))
    job.say(f"확인하는 중 (SHA-256): {to.name}", size); h = hashlib.sha256()
    with open(part, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b); job.done += len(b)
            if job.stop.is_set(): raise Cancelled
    if h.hexdigest() != sha:
        part.unlink(); raise RuntimeError(f"{to.name}: SHA-256이 달라서 지웠어요. 다시 받아 주세요.")
    os.replace(part, to)


def unpack(archive: Path, to: Path):
    job.say(f"압축 푸는 중: {archive.name}"); tmp = to.with_name(to.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z: z.extractall(tmp)                   # zipfile drops .. and drive letters itself
    else:
        with tarfile.open(archive) as t: t.extractall(tmp, filter="data")
    inner = list(tmp.iterdir()); src = inner[0] if len(inner) == 1 and inner[0].is_dir() else tmp
    shutil.rmtree(to, ignore_errors=True); os.replace(src, to); shutil.rmtree(tmp, ignore_errors=True)


def _asset(a, folder) -> dict:
    if not str(a.get("digest", "")).startswith("sha256:"): raise RuntimeError(f"{a['name']}: 배포 페이지에 SHA-256이 없어요.")
    return {"name": a["name"], "url": a["browser_download_url"], "size": a["size"], "sha": a["digest"][7:], "folder": folder}


def _cublas() -> dict:
    base = "https://developer.download.nvidia.com/compute/cuda/redist/"
    with _open(base) as r: v = re.findall(r"redistrib_(13\.\d+\.\d+)\.json", r.read().decode())
    v = max(set(v), key=lambda s: [int(x) for x in s.split(".")]); c = _get(f"{base}redistrib_{v}.json")["libcublas"]
    q = c[("windows-arm64" if ARM else "windows-x86_64") if WIN else "linux-sbsa" if ARM else "linux-x86_64"]
    return {"name": q["relative_path"].rsplit("/", 1)[-1], "url": base + q["relative_path"], "size": int(q["size"]), "sha": q["sha256"], "folder": "basalt", "license": "NVIDIA CUDA EULA"}


def _engine_files(engine: str) -> list[dict]:
    """The archives of the newest release for this computer."""
    if engine == "basalt":
        tag = ("windows" if WIN else "linux") + ("-arm64" if ARM else "-x64"); r = _get("https://api.github.com/repos/jesdga95/basalt/releases/latest")
        a = next((a for a in r["assets"] if re.fullmatch(rf"basalt-v[\d.]+-{tag}\.(zip|tar\.gz)", a["name"])), None)
        if not a: raise RuntimeError("이 PC용 Basalt 배포 파일을 찾지 못했어요.")
        return [_asset(a, "basalt"), _cublas()]
    if engine == "strata":
        key = f"{'windows' if WIN else 'macos' if MAC else 'linux'}-{('arm64' if MAC else 'aarch64') if ARM else 'x86_64'}"; base = "https://github.com/Niko1221/Strata/releases/latest/download/"
        with _open(base + "install-manifest.txt") as r: rows = [l.split() for l in r.read().decode().splitlines()]
        q = next((q for q in rows if len(q) == 5 and q[0] == key), None)
        if not q: raise RuntimeError("이 PC용 Strata 배포 파일을 찾지 못했어요.")
        return [{"name": q[2], "url": base + q[2], "size": int(q[4]), "sha": q[3], "folder": "strata"}]
    g = computer()["gpu"] or {}; arch = "arm64" if ARM else "x64"
    if MAC: want = [rf"llama-b\d+-bin-macos-{arch}\."]
    else:
        o = "win" if WIN else "ubuntu"; cpu = rf"llama-b\d+-bin-win-cpu-{arch}\." if WIN else rf"llama-b\d+-bin-ubuntu-{arch}\."
        cuda = [rf"llama-b\d+-bin-{o}-cuda-{major}\.\d+-{arch}\." for major in ((13, 12) if int(g.get("driver", "0").split(".")[0]) >= 580 else (12,))] if g.get("nvidia") else []
        want = cuda + ([rf"llama-b\d+-bin-{o}-vulkan-{arch}\."] if g else []) + [cpu]
    rel = [r for r in _get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15") if re.fullmatch(r"b\d+", r["tag_name"])]
    for w in want:                                                             # the best kind first, in the newest release that has it
        for r in rel:
            a = next((a for a in r["assets"] if re.match(w, a["name"])), None)
            if not a: continue
            out = [_asset(a, "llama.cpp")]
            if "cuda" in a["name"]:
                v = re.search(r"-cuda-([\d.]+)-", a["name"])[1]; c = next((c for c in r["assets"] if c["name"].startswith("cudart-") and f"-bin-{o}-cuda-{v}-{arch}." in c["name"]), None)
                if not c: continue
                out.append({**_asset(c, "llama.cpp"), "license": "NVIDIA CUDA EULA"})
            return out
    raise RuntimeError("이 PC용 llama.cpp 배포 파일을 찾지 못했어요.")


def _pack_files(engine: str, pack: str) -> list[dict]:
    p = ENGINES[engine]["packs"][pack]
    if "hf" not in p: return []
    repo, rev, lic = p["hf"]; out = []
    for folder in sorted({f.rpartition("/")[0] for f in p["files"]}):
        for q in _get(f"https://huggingface.co/api/models/{repo}/tree/{rev}" + (f"/{folder}" if folder else "")):
            if q["path"] in p["files"]:
                out.append({"name": q["path"].rsplit("/", 1)[-1], "url": f"https://huggingface.co/{repo}/resolve/{rev}/{q['path']}", "size": q["size"], "sha": q["lfs"]["oid"], "license": lic, "model": True})
    if len(out) != len(p["files"]): raise RuntimeError("모델 파일 목록이 바뀌었어요.")
    return out


def plan(engine: str, pack: str | None = None, with_engine: bool | None = None) -> dict:
    """What an installation would download, from where, to where. Changes nothing."""
    if engine not in ENGINES: raise ValueError("engine: " + ", ".join(ENGINES))
    pack = pack or recommend(engine); have = find(True)[engine]
    if pack not in ENGINES[engine]["packs"]: raise ValueError("pack: " + ", ".join(ENGINES[engine]["packs"]))
    if with_engine is None: with_engine = have["exe"] is None
    files = _engine_files(engine) if with_engine else []; models = home() / "models"
    if pack not in have["packs"]: files += _pack_files(engine, pack)
    warn = [w for w in (why_not(engine),) if w]; p = ENGINES[engine]["packs"][pack]; pc = computer(); v = (pc["gpu"] or {}).get("vram", 0); left = 0; later = 0
    if p["vram"] > v + .8: warn.append(f"이 모델은 그래픽 메모리 {p['vram']}GB용이에요 (이 PC {v:g}GB). 느리거나 안 켜질 수 있어요.")
    if engine == "llama.cpp" and p["gb"] > v + pc["ram"] - 4: warn.append("그래픽 메모리와 RAM을 합쳐도 모델보다 작아요. 많이 느릴 수 있어요.")
    for f in files:
        to = (models if f.get("model") else home() / "downloads") / f["name"]; f["to"] = str(to); part = to.with_name(to.name + ".part")
        left += f["size"] - (f["size"] if to.exists() and to.stat().st_size == f["size"] else part.stat().st_size if part.exists() else 0)
        if not f.get("model"): later += int(f["size"] * 2.5)                       # unpacked
    if engine == "strata" and pack not in have["packs"]:
        later += int(p["gb"] * GB); warn.append(f"Strata는 처음 시작할 때 자기 엔진과 모델(약 {p['gb']:g}GB)을 직접 받아요.")
    at = home()
    while not at.exists(): at = at.parent
    free = shutil.disk_usage(at).free
    if left + later > free * .97: warn.append(f"공간이 모자라요: {(left + later) / GB:.1f}GB가 필요한데 {free / GB:.1f}GB 남았어요. 다른 폴더를 골라 주세요.")
    return {"engine": engine, "pack": pack, "folder": str(home()), "files": files, "download": left, "free": free, "fits": left + later <= free * .97, "warnings": warn}


def _uv() -> list:
    """uv (astral.sh), which Basalt sets its Python packages up with; a private copy when there is none."""
    w = shutil.which("uv")
    if w: return [w]
    d = home() / "tools"; exe = d / "bin" / ("uv" + EXE)
    if not exe.exists():
        job.say("uv 설치 중 (PyPI)"); code, t = run([sys.executable, "-m", "pip", "install", "--target", d, "uv"], 600)
        if code or not exe.exists(): raise RuntimeError("uv를 설치하지 못했어요. https://docs.astral.sh/uv/ 에서 설치한 뒤 다시 해 주세요.\n" + t[-400:])
    return [exe]


def install(engine: str, pack: str | None = None, with_engine: bool | None = None):
    """Runs the plan. Safe to repeat: finished files are kept, broken downloads go on."""
    if not job.lock.acquire(blocking=False): raise RuntimeError("이미 설치하는 중이에요.")
    try:
        job.clear(); job.stop.clear(); job.running = True; job.say("받을 파일을 확인하는 중")
        p = plan(engine, pack, with_engine); bad = why_not(engine)
        if bad: raise RuntimeError(bad)
        if not p["fits"]: raise RuntimeError(p["warnings"][-1])
        for f in p["files"]: download(f["url"], Path(f["to"]), f["size"], f["sha"])
        arch = [f for f in p["files"] if not f.get("model")]
        if arch:
            to = home() / ENGINES[engine]["title"].lower()
            for f in arch[::-1]:                                                # extras first, the engine itself decides the folder
                unpack(Path(f["to"]), to if f is arch[0] else to.with_name(to.name + "-libs"))
            libs = to.with_name(to.name + "-libs"); exe = next((x for x in _walk(to, 5) if x.name in ("basalt" + EXE, "llama-server" + EXE)), None)
            if exe and libs.exists():                                           # run-time libraries beside the program
                for x in _walk(libs, 6):
                    if re.search(r"\.dll$|\.so(\.\d+)*$", x.name) and not (exe.parent / x.name).exists(): shutil.move(str(x), exe.parent / x.name)
                shutil.rmtree(libs, ignore_errors=True)
            if engine == "basalt":
                uv = _uv(); job.say("Basalt의 파이썬 패키지 설치 중 (uv sync)"); code, t = run([*uv, "sync"], 1800, cwd=to)
                if code: raise RuntimeError("uv sync 실패: " + t[-600:])
                code, t = run([exe, "doctor"], 120, env=_env(exe), cwd=to); print(t, flush=True)
                if code: raise RuntimeError("basalt doctor: " + t[-800:])
            for f in arch: Path(f["to"]).unlink(missing_ok=True)
        find(True); save(engine=engine, pack=p["pack"]); job.say("설치 완료")
    except Cancelled:
        job.say("멈췄어요. 다시 누르면 이어서 받아요.")
    except Exception as err:
        job.error = str(err) or repr(err); print("[engines]", repr(err), flush=True); raise
    finally:
        job.running = False; job.lock.release()


# ---------------------------------------------------------------- running it
def _env(exe) -> dict:
    e = dict(os.environ); d = str(Path(exe).parent); k = "PATH" if WIN else "DYLD_LIBRARY_PATH" if MAC else "LD_LIBRARY_PATH"
    e[k] = d + (os.pathsep + e[k] if e.get(k) else ""); e.pop("VIRTUAL_ENV", None); return e


def command(engine: str, exe: str, pack: str, files: list, port: int) -> list[str]:
    if engine == "basalt":
        return [exe, "serve", files[0], "--alias", "qwen4", "--kv", "int8", "--max-context", str(CONTEXT), "--ple-io", "direct", "--vision", "dynamic", "--host", "127.0.0.1", "--port", str(port)]
    if engine == "llama.cpp":
        return [exe, "-m", files[0], "--mmproj", files[1], "--alias", "qwen4", "-c", str(CONTEXT), "-np", "1", "--jinja", "--host", "127.0.0.1", "--port", str(port)]
    return [exe, "launch", "--family", "qwen4-35b-a3b", "--model", pack, "--context", "32k", "--vision", "on", "--parallel", "1", "--port", str(port), "--yes", "--no-tui"]


def _image(pid: int) -> str:
    """The program a process id belongs to now ('' = gone)."""
    if WIN:
        k = ctypes.windll.kernel32; k.OpenProcess.restype = ctypes.c_void_p; h = k.OpenProcess(0x1000, False, pid)
        if not h: return ""
        n = ctypes.c_uint32(1024); b = ctypes.create_unicode_buffer(1024); code = ctypes.c_uint32()
        k.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code)); ok = k.QueryFullProcessImageNameW(ctypes.c_void_p(h), 0, b, ctypes.byref(n)); k.CloseHandle(ctypes.c_void_p(h))
        return b.value if ok and code.value == 259 else ""
    try: return os.readlink(f"/proc/{pid}/exe")
    except OSError: return run(["ps", "-o", "comm=", "-p", pid])[1].strip() if MAC else ""


def ours() -> dict | None:
    """The server this program started, if it is still that one."""
    r = settings().get("running")
    if not r: return None
    if r["engine"] == "strata": return r
    p = _image(r["pid"]); return r if p and os.path.basename(p).lower() == os.path.basename(r["exe"]).lower() else None


def ready(url: str) -> dict | None:
    """Health of an OpenAI-compatible server: None = nothing there, {ready: bool, model}"""
    base = url.rstrip("/").removesuffix("/v1")
    try:
        with _open(base + "/health", timeout=3) as r: h = json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as err:
        return {"ready": False, "model": None} if err.code == 503 else None
    except (OSError, ValueError):
        return None
    ok = not isinstance(h, dict) or (h.get("loaded", True) is not False and h.get("status", "ok") not in ("loading", "starting", "error")); name = None
    if ok:
        try:
            with _open(base + "/v1/models", timeout=3) as r: name = json.loads(r.read())["data"][0]["id"]
        except (OSError, ValueError, KeyError, IndexError, TypeError): pass
    return {"ready": ok, "model": name}


def endpoint() -> tuple[str, str]:
    """(url, model name) that review.py talks to: QWEN_URL, else our own server, else the usual port."""
    r = ours(); url = os.environ.get("QWEN_URL") or (f"http://127.0.0.1:{r['port']}/v1" if r else "http://127.0.0.1:8080/v1")
    if os.environ.get("QWEN_MODEL"): return url, os.environ["QWEN_MODEL"]
    return url, (ready(url) or {}).get("model") or "qwen4"


def _port(want=8080) -> int:
    for p in (want, *range(8091, 8120)):
        with socket.socket() as s:
            if WIN: s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try: s.bind(("127.0.0.1", p)); return p
            except OSError: continue
    raise RuntimeError("빈 포트가 없어요.")


def log_file() -> Path:
    return home() / "server.log"


def tail(n=1500) -> str:
    try: return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", log_file().read_bytes()[-n:].decode("utf8", "replace"))
    except OSError: return ""


def start(engine: str | None = None, pack: str | None = None) -> dict:
    """Starts the server in the background; ready() tells when it answers."""
    if ours(): raise RuntimeError("이미 켜져 있어요.")
    s = settings(); engine = engine or s.get("engine") or recommended_engine()
    if engine not in ENGINES: raise ValueError("engine: " + ", ".join(ENGINES))
    h = find(True)[engine]
    if not h["exe"]: raise RuntimeError(f"{ENGINES[engine]['title']}이(가) 아직 설치되지 않았어요.")
    if why_not(engine): raise RuntimeError(why_not(engine))
    if engine == "strata": pack = pack or (s.get("pack") if s.get("pack") in ENGINES[engine]["packs"] else recommend(engine)); files = []
    else:
        pack = pack or next((p for p in (s.get("pack"), recommend(engine)) if p in h["packs"]), next(iter(h["packs"]), None))
        if pack not in h["packs"]: raise RuntimeError("모델 파일이 아직 없어요. 먼저 설치해 주세요.")
        files = h["packs"][pack]["files"]
    port = _port(); cmd = command(engine, h["exe"], pack, files, port); home().mkdir(parents=True, exist_ok=True); env = _env(h["exe"])
    if engine == "strata" and home() in Path(h["exe"]).parents: env["STRATA_DATA_DIR"] = str(home() / "strata-data")     # our own copy keeps its files with it
    if engine == "strata" and '"running": []' not in run([h["exe"], "launch", "--status", "--output", "json"], 60, env=env)[1]:
        raise RuntimeError("Strata가 이미 다른 곳에서 켜져 있어요. 그대로 쓰려면 QWEN_URL을 그 주소로 설정해 주세요.")
    kw = {"creationflags": 0x08000000 | 0x200} if WIN else {"start_new_session": True}
    with open(log_file(), "wb") as log:
        log.write((" ".join(cmd) + "\n").encode()); log.flush()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=Path(h["exe"]).parent.parent if engine == "basalt" else home(), env=env, **kw)
    threading.Thread(target=p.wait, daemon=True).start()                        # no zombie on Linux
    r = {"engine": engine, "pack": pack, "pid": p.pid, "exe": h["exe"], "port": port}; save(engine=engine, pack=pack, running=r); return r


def stop() -> bool:
    """Ends the server started by start(), and nothing else."""
    r = ours(); save(running=None)
    if not r: return False
    if r["engine"] == "strata":
        env = _env(r["exe"])
        if home() in Path(r["exe"]).parents: env["STRATA_DATA_DIR"] = str(home() / "strata-data")
        code, t = run([r["exe"], "launch", "--stop"], 360, env=env)
        if code: raise RuntimeError(t[-400:])
        return True
    if WIN: run(["taskkill", "/PID", r["pid"], "/T", "/F"])
    else:
        os.killpg(r["pid"], signal.SIGTERM)
        for _ in range(60):
            if not _image(r["pid"]): break
            time.sleep(.25)
        else: os.killpg(r["pid"], signal.SIGKILL)
    return True


def status() -> dict:
    f = find(); r = ours(); url, model = endpoint(); live = ready(url); s = settings()
    return {"computer": computer(), "folder": str(home()), "folders": s.get("folders", []), "engine": s.get("engine") or recommended_engine(), "pack": s.get("pack"),
            "engines": {k: {"title": e["title"], "about": e["about"], "home": e["home"], "license": e["license"], "why_not": why_not(k), "exe": f[k]["exe"], "recommended": recommend(k),
                            "packs": [{"name": n, "vram": p["vram"], "gb": p["gb"], "have": n in f[k]["packs"]} for n, p in e["packs"].items()]
                            + [{"name": n, "vram": None, "gb": None, "have": True} for n in f[k]["packs"] if n not in e["packs"]]} for k, e in ENGINES.items()},
            "running": r, "url": url, "model": model, "state": "ready" if live and live["ready"] else "loading" if live or r else "off", "job": job.json(),
            "log": tail(600) if r and not (live and live["ready"]) else ""}


def use(folder: str) -> dict:
    """Also look for engines and models here."""
    p = Path(folder).expanduser()
    if not p.is_dir() or p.parent == p: raise ValueError("드라이브 전체가 아닌, 있는 폴더를 적어 주세요.")
    save(folders=sorted({*settings().get("folders", []), str(p.resolve())})); return find(True)


def put(folder: str):
    """Install into this folder from now on."""
    p = Path(folder).expanduser()
    if not p.is_absolute(): raise ValueError("전체 경로를 적어 주세요.")
    p.mkdir(parents=True, exist_ok=True); old = home(); s = settings(); keep = set(s.get("folders", []))
    if old.exists() and old != p: keep.add(str(old))
    save(home=str(p), folders=sorted(keep)); find(True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = a.add_subparsers(dest="do", required=True)
    sub.add_parser("status"); q = sub.add_parser("install"); q.add_argument("engine", choices=ENGINES, nargs="?"); q.add_argument("--pack"); q.add_argument("--update", action="store_true", help="the engine again, newest release"); q.add_argument("--yes", action="store_true"); q.add_argument("--plan", action="store_true"); q.add_argument("--folder")
    q = sub.add_parser("use"); q.add_argument("folder"); q = sub.add_parser("start"); q.add_argument("engine", choices=ENGINES, nargs="?"); q.add_argument("--pack"); sub.add_parser("stop")
    o = a.parse_args()
    if o.do == "status":
        s = status(); pc = s["computer"]; g = pc["gpu"]; print(f"{pc['os']}, RAM {pc['ram']} GB, " + (f"{g['name']} {g['vram']} GB" if g else "no graphics card found"))
        for k, e in s["engines"].items():
            print(f"\n{e['title']}: {e['exe'] or 'not installed'}" + (f"\n  ! {tr(e['why_not'])}" if e["why_not"] else ""))
            for p in e["packs"]: print(f"  {'[x]' if p['have'] else '[ ]'} {p['name']}" + (f"  {p['gb']} GB, for {p['vram']} GB cards" if p["gb"] else "") + ("  <- recommended" if p["name"] == e["recommended"] else ""))
        print(f"\nserver: {s['state']} {s['url']}")
    elif o.do == "install":
        if o.folder: put(o.folder)
        e = o.engine or recommended_engine(); p = plan(e, o.pack, True if o.update else None); print(f"{ENGINES[e]['title']}, {p['pack']} -> {p['folder']}")
        for f in p["files"]: print(f"  {f['size'] / GB:6.2f} GB  {f['url']}  ({f.get('license', ENGINES[e]['license'])})")
        for w in p["warnings"]: print("  !", tr(w))
        print(f"  to download: {p['download'] / GB:.1f} GB, free: {p['free'] / GB:.0f} GB")
        if o.plan or not (o.yes or input("Download? [y/N] ").strip().lower() == "y"): return

        def show():
            while True:
                time.sleep(2)
                if job.total: print(f"\r  {job.done / GB:.2f} / {job.total / GB:.2f} GB ", end="", flush=True)
        threading.Thread(target=show, daemon=True).start()
        try: install(e, p["pack"], True if o.update else None)
        except (KeyboardInterrupt, RuntimeError, OSError) as err: sys.exit(tr(str(err)) or "stopped")
    elif o.do == "use":
        for k, v in use(o.folder).items(): print(k, v["exe"], list(v["packs"]))
    elif o.do == "start":
        r = start(o.engine, o.pack); print(r); t = time.time(); url = f"http://127.0.0.1:{r['port']}/v1"
        while not (ready(url) or {}).get("ready"):
            if r["engine"] != "strata" and not ours(): print(tail(3000)); sys.exit("the server ended")
            time.sleep(1)
        print(f"ready after {time.time() - t:.0f} s: {url}")
    else: print("stopped" if stop() else "nothing of ours was running")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr): s.reconfigure(errors="replace")
    try: main()
    except (RuntimeError, ValueError) as e: sys.exit(tr(str(e)))
