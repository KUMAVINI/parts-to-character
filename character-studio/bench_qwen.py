# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""How long the whole way takes with the local model, and how close the result is. Pictures go in as they are, nobody corrects.

    python bench_qwen.py                     all of characters/ -> output/bench_qwen (pictures, results.json)
    python bench_qwen.py cat --engine basalt

Per character: pictures -> smooth model -> block model -> start Qwen4 -> Qwen4 compares and corrects (up to 3 rounds).
Overlap: outline of the model against the outline of the picture, seen from the front, the side and the back
(area in both / area in either, 1 = the same). It says nothing about faces or surface quality: look at the pictures."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import requests
import trimesh
from PIL import Image, ImageDraw

import engines
import preview
from render import render

HERE = Path(__file__).resolve().parent
YAW = {"front": 0, "side": 90, "back": 180}
PX = 640


def mask_of(im) -> np.ndarray:
    ys, xs = np.nonzero(im); return im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def overlap(glb: Path, pics: dict) -> dict:
    """Both outlines scaled to the same height and laid on each other at the middle of their boxes."""
    m = trimesh.load(glb, force="mesh", process=False); m = trimesh.Trimesh(m.vertices, m.faces, process=False)
    im = np.asarray(render(m, [YAW[v] for v in pics], PX, clay=True)); w = im.shape[1] // len(pics); out = {}
    for i, (v, p) in enumerate(pics.items()):
        a = mask_of((im[:, i * w:(i + 1) * w] != 45).any(-1)); b = mask_of(np.asarray(p)[..., 3] > 127)
        b = np.asarray(Image.fromarray(b).resize((max(1, round(b.shape[1] * a.shape[0] / b.shape[0])), a.shape[0]))); W = max(a.shape[1], b.shape[1])
        pad = lambda q: np.pad(q, ((0, 0), ((W - q.shape[1]) // 2, W - q.shape[1] - (W - q.shape[1]) // 2)))
        a, b = pad(a), pad(b); out[v] = round(float((a & b).sum() / (a | b).sum()), 3)
    return out


def tile(im: Image.Image, text: str, size=(PX * 3 // 4, PX)) -> Image.Image:
    if im.mode == "RGBA": bg = Image.new("RGB", im.size, (138, 143, 152)); bg.paste(im, mask=im.split()[3]); im = bg
    k = min(size[0] / im.width, size[1] / im.height); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    out = Image.new("RGB", size, (138, 143, 152)); out.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2)); ImageDraw.Draw(out).text((8, 8), text, fill=(255, 255, 255), font_size=20); return out


def middle(im: Image.Image) -> Image.Image:
    return im.crop((im.width // 8, 0, im.width - im.width // 8, im.height))


def picture(out: Path, name: str, pics: dict):
    yaw = (0, 40, 90, 180); im = preview.shoot([(out / f"{name}_smooth.glb", False, -y, .8, 1.72) for y in yaw]); src = [pics[v] for v in ("front", "back", "side") if v in pics]
    rows = [[tile(src[0], "picture"), *(tile(middle(i), f"smooth model {y}°") for i, y in zip(im, yaw))]]
    for j, (k, text) in enumerate((("blocks", "blocks"), ("qwen", "blocks + Qwen4")), 1):
        s = render(str(out / f"{name}_{k}.glb"), yaw, PX, toon=True); w = s.width // 4
        rows.append([tile(src[j % len(src)], "picture"), *(tile(s.crop((i * w, 0, (i + 1) * w, PX)), f"{text} {y}°") for i, y in enumerate(yaw))])
    Image.fromarray(np.concatenate([np.concatenate([np.asarray(t) for t in q], 1) for q in rows])).save(out / f"{name}.jpg", quality=88)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("names", nargs="*"); a.add_argument("--engine"); a.add_argument("--pack"); a.add_argument("--resolution", type=int, default=512); o = a.parse_args()
    out = Path(os.environ.get("STUDIO_OUTPUT") or HERE / "output") / "bench_qwen"; out.mkdir(parents=True, exist_ok=True)
    names = o.names or sorted(p.parent.name for p in (HERE / "characters").glob("*/side.png")); results = {}
    for name in names:
        src = HERE / "characters" / name; pics = {v: Image.open(src / f"{v}.png").convert("RGBA") for v in YAW if (src / f"{v}.png").exists()}
        work = Path(tempfile.mkdtemp()); base = "http://127.0.0.1:8797"; sec = {}; t0 = time.time()        # a server of its own: "from a cold start"
        with open(out / "server.log", "ab") as log:
            pr = subprocess.Popen([sys.executable, HERE / "server.py"], cwd=HERE, stdout=log, stderr=log, env={**os.environ, "STUDIO_OUTPUT": str(work), "STUDIO_PORT": "8797"})
        try:
            def call(path, **k):
                t = time.time(); r = requests.post(base + path, timeout=3600, **k)
                if not r.ok: raise RuntimeError(f"{path}: {r.text[:500]}")
                return r.json(), round(time.time() - t, 1)
            while True:
                try: requests.get(base + "/api/progress", timeout=2); break
                except requests.RequestException:
                    if pr.poll() is not None: raise RuntimeError("the server ended, see " + str(out / "server.log"))
                    time.sleep(.3)
            sec["program start"] = round(time.time() - t0, 1)
            auto, sec["pictures -> smooth model"] = call("/api/auto", files=[("files", (f"{v}.png", open(src / f"{v}.png", "rb"), "image/png")) for v in pics])
            body = {"resolution": o.resolution, "use_side": "side" in pics, "use_body": json.loads((src / "character.json").read_text("utf8"))["kind"] == "human"}
            first, sec["block model"] = call("/api/blocks", json=body); shutil.copy(work / "blocks.glb", out / f"{name}_blocks.glb"); shutil.copy(work / "model.glb", out / f"{name}_smooth.glb")
            t = time.time(); run, _ = call("/api/llm/start", json={"engine": o.engine, "pack": o.pack})
            while (s := requests.get(base + "/api/llm", timeout=60).json())["state"] != "ready":
                if s["state"] == "off" or time.time() - t > 1800: raise RuntimeError("Qwen4 did not start:\n" + engines.tail(3000))
                time.sleep(1)
            sec["start Qwen4"] = round(time.time() - t, 1)
            rev, sec["Qwen4 checks and corrects"] = call("/api/review", json={**body, "rounds": 3}); shutil.copy(work / "blocks.glb", out / f"{name}_qwen.glb")
        finally:
            try: requests.post(base + "/api/llm/stop", timeout=400)
            except requests.RequestException: pass
            pr.terminate(); pr.wait(20); shutil.rmtree(work, ignore_errors=True)
        r = results[name] = {"seconds": sec, "total": round(sum(sec.values()), 1), "engine": run["engine"], "pack": run["pack"], "pictures": list(auto and pics), "triangles": auto["stats"]["faces"], "blocks": first["blocks"],
                             "rounds": rev["review"], "overlap": {k: overlap(out / f"{name}_{k}.glb", pics) for k in ("smooth", "blocks", "qwen")}}
        picture(out, name, pics)
        print(name, json.dumps(r, ensure_ascii=False, indent=1), flush=True)
        g = engines.computer(); (out / "results.json").write_text(json.dumps({"computer": {**g, "cpu": platform.processor()}, "characters": results}, ensure_ascii=False, indent=1), "utf8")


if __name__ == "__main__":
    main()
