# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Characters from parts as tools for any AI that speaks MCP (Claude Code, Cursor, Codex ...). The AI program starts this
file by itself and ends it again; there is no server to keep running. The tools work on this computer only, but the AI that
calls them sees the drawings and renders: with a cloud AI they go to its provider.

    claude mcp add --scope user parts-to-character -- <folder>/.venv/Scripts/python.exe <folder>/mcp_server.py      (Windows)
    {"mcpServers": {"parts-to-character": {"command": "<folder>/.venv/bin/python", "args": ["<folder>/mcp_server.py"]}}}

Protocol: JSON-RPC 2.0, one message per line on stdin and stdout; everything a library prints goes to stderr."""
from __future__ import annotations

import base64
import copy
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("STUDIO_CHARACTERS") or Path(os.environ.get("STUDIO_OUTPUT") or HERE / "output") / "my_characters")
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

GUIDE = """Build an anime character or animal person as a 3D model from separate parts, close to a drawing.
1. new: copy the nearest example (list shows them) and give it the drawing. The drawing is scaled to the example's height, so
   all numbers are pixels of one shared picture: x right, y down, z towards the viewer; center = middle line, foot = floor.
2. look: drawing and model side by side with a pixel ruler. Read positions there. Start with the whole figure, then the head.
3. read a part, edit its numbers, look again. One area at a time: outline of the big parts first, then face and hair, colours,
   small things last. undo takes an edit back.
4. export when it looks right from all sides (look with view 40, 90, 180).
Never guess colours: colours gives them. mirror:true makes the left twin; give x on the right half (x > center).

character.json
 head.face    eye_y, eye_dx (half distance of the eyes), nose_y, mouth_y, chin, mouth (width factor), iris (size factor),
              eye_wide / lid_top / lid_low (factors), eye_tilt, jaw [[y, half width], ...] from below the eyes to the chin
 head.iris    colours edge, top, mid, low, glow, pupil; head.skin, head.lash, head.neck_color
 head.expression  {"BRW_Sorrow": .4}: also BRW_Angry, BRW_Fun, EYE_Close, MTH_Fun ... (0..1)
 head.scalp / inner  rows [y, x0, x1, z_back, z_front] of the skull the hair lies on; outer and close to the head
              They give the hair its outline: measure them in the drawing first, before any lock. Hems below the last narrow row
              hang down; short hair needs rows that narrow towards the neck. head.skull hem [[angle, y], ...] is the skin-tight layer.
 head.hair    color, shine {y, h, color}, rows: groups of flat locks. A group has either
              a [from, to] angle, n locks, hem [[angle, y], ...], or locks [{a0, a1, hem [y at a0, y at a1], ...}].
              Angles go round the head: 0 front, 90 the picture's right, 180 back. lift off the head, thick, tip (width left at
              the end, 0 = pointed), lean (degrees the tip drifts), curl, start (where the taper begins), on "inner", mirror.
              cap [[angle, y], ...] is the scalp cover under the locks: it must end above every hem.
 head.fringe  hem: where the fringe ends (its shadow on the face)
 (animals)    head.clay balls and cones {ball [x,y,z], r, k (how softly it melts in), cut, mirror}, outline {width, front, back},
              eye, nose, ears {a, b, tip, depth, color, inside}, shapes (markings), fur_rows, whiskers
 clothes.parts, by kind
   loft   rows [y, x0, x1, z_back, z_front]: bodies, skirts (pleats), legs, shoes
   limb   points [x, y, z, r] or [x, y, z, r across, r deep]: arms, sleeves, tails, bows
   sheet  cloth on a loft (on): angles [from, to], top and hem [[angle, y], ...], lift, thick: collars, hoods, capes
   blob   at [x, y, z], size [rx, ry, rz], tilt
   also   color, open (wall thickness of a cloth end), fold shirt|sleeve|arm|boot|drape, waist, under (shadow above this y),
          pattern [{kind net|ribs|stripes|beyond|vee, color, ...}], border, res [rows, columns], guide (invisible, for sheets)
   A loft used by on must stand earlier in the list.
 clothes.strings  thin tubes on a loft: on, r, lift, paths [[[x, y], ...], ...]
 clothes.hands    wrist, tip (finger ends), skin, glove, glove_to (0 = no glove, .5 = half)
 drawing      skip (parts that keep their own colours), bare (hair groups without the drawing), doubt / blank {front|back:
              boxes or polygons} where the drawing must not be used (things the model does not have there)"""

TOOLS = [
    ("list", "Characters to start from and your own. Call this first; it also returns the guide to the format.", {}, []),
    ("new", "Start a character from an example and one drawing per view (standing, arms slightly away, plain or transparent background).",
     {"name": {"type": "string", "description": "letters, digits, - and _"}, "example": {"type": "string"}, "front": {"type": "string", "description": "image file"},
      "back": {"type": "string"}, "side": {"type": "string", "description": "facing right"}}, ["name", "example"]),
    ("look", "Drawing (left) and model (right) at the same scale with a pixel ruler. y0..y1 = the part of the height to show, default all.",
     {"name": {"type": "string"}, "view": {"type": "integer", "description": "degrees: 0 front, 40, 90 side, 180 back, 320 ...", "default": 0},
      "y0": {"type": "number"}, "y1": {"type": "number"}, "clay": {"type": "boolean", "description": "plain grey, to judge the shape"}}, ["name"]),
    ("colours", "Main colours of the drawing inside boxes [x0, y0, x1, y1], and how far the figure reaches there (left, right).",
     {"name": {"type": "string"}, "boxes": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}, "view": {"type": "string", "enum": ["front", "side", "back"], "default": "front"}}, ["name", "boxes"]),
    ("read", "Part of character.json. Path like head/face or clothes/parts/skirt/rows (list items by their name or number). Without a path: the contents in short.",
     {"name": {"type": "string"}, "path": {"type": "string"}}, ["name"]),
    ("edit", "Change values; all or nothing, checked by building. op set (default; creates a missing key), add (append to a list) or remove.",
     {"name": {"type": "string"}, "changes": {"type": "array", "items": {"type": "object", "properties": {"path": {"type": "string"}, "value": {}, "op": {"type": "string", "enum": ["set", "add", "remove"]}}, "required": ["path"]}}}, ["name", "changes"]),
    ("undo", "Take back the last edit.", {"name": {"type": "string"}}, ["name"]),
    ("export", "Save the model as a GLB file (default: next to the character).", {"name": {"type": "string"}, "to": {"type": "string", "description": "full path ending in .glb"},
     "detail": {"type": "number", "description": "0.4 to 1, default 0.7: fineness of the cloth"}, "overwrite": {"type": "boolean"}}, ["name"]),
]
READ_ONLY = {"list", "look", "colours", "read"}


class Problem(Exception):
    """Something the caller can put right."""


# ---------------------------------------------------------------- characters on disk
def folder(name: str, own=False) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name or ""): raise Problem("name: letters, digits, - and _ only")
    if (HOME / name / "character.json").exists(): return HOME / name
    if (HERE / "characters" / name / "character.json").exists():
        if own: raise Problem(f"{name} is an example and stays as it is. Make your own with new.")
        return HERE / "characters" / name
    raise Problem(f"no character called {name}. There are: " + ", ".join(sorted({p.parent.name for r in (HOME, HERE / 'characters') for p in r.glob('*/character.json')})))


def load(name):
    import character
    return character.load(folder(name))


def save(d: Path, spec: dict):
    f = d / "character.json"; h = d / "history"; h.mkdir(exist_ok=True)
    if f.exists():
        n = max((int(p.stem) for p in h.glob("*.json")), default=0) + 1; shutil.copy(f, h / f"{n}.json"); (h / f"{n - 40}.json").unlink(missing_ok=True)
    tmp = d / "character.tmp"; tmp.write_text(text(spec) + "\n", "utf8"); os.replace(tmp, f)


def text(o, d=0) -> str:
    """JSON with short lists on one line."""
    one = json.dumps(o, ensure_ascii=False)
    if len(one) < 150 or d > 5: return one
    p = " " * (d + 1)
    if isinstance(o, dict): return "{\n" + ",\n".join(f"{p}{json.dumps(k)}: {text(v, d + 1)}" for k, v in o.items()) + "\n" + " " * d + "}"
    return "[\n" + ",\n".join(p + text(v, d + 1) for v in o) + "\n" + " " * d + "]"


def key(o, k, path):
    """One step of a path."""
    if isinstance(o, dict):
        if k in o: return k
        raise Problem(f"{path}: no '{k}' here. There is: {', '.join(o)}")
    if isinstance(o, list):
        named = [i for i, x in enumerate(o) if isinstance(x, dict) and x.get("name") == k]
        if named: return named[0]
        if re.fullmatch(r"-?\d+", k) and -len(o) <= int(k) < len(o): return int(k)
        raise Problem(f"{path}: no '{k}' in this list of {len(o)}" + (": " + ", ".join(str(x["name"]) for x in o if isinstance(x, dict) and "name" in x) if any(isinstance(x, dict) and "name" in x for x in o) else ""))
    raise Problem(f"{path}: goes deeper than there is anything")


def walk(o, path):
    for k in [k for k in (path or "").split("/") if k]: o = o[key(o, k, path)]
    return o


def change(spec, c):
    if not isinstance(c, dict) or not c.get("path"): raise Problem("every change needs a path")
    path, op = c["path"].strip("/"), c.get("op", "set"); up, _, last = path.rpartition("/")
    if op not in ("set", "add", "remove"): raise Problem("op: set, add or remove")
    if op != "remove" and "value" not in c: raise Problem(f"{path}: value is missing")
    if op == "add":
        o = walk(spec, path)
        if not isinstance(o, list): raise Problem(f"{path} is not a list")
        o.append(c["value"]); return
    o = walk(spec, up)
    if op == "remove": del o[key(o, last, path)]
    elif isinstance(o, dict): o[last] = c["value"]
    else: o[key(o, last, path)] = c["value"]


def sane(o, path=""):
    """Numbers a grid or picture is made from must stay small; none may be infinite."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("res", "nv", "nu", "n", "pleats", "teeth", "count", "faces"):
                top = 60000 if k == "faces" else 400
                if any(not isinstance(x, (int, float)) or x < 1 or x > top for x in (v if isinstance(v, list) else [v])): raise Problem(f"{path}/{k}: 1 to {top}")
            sane(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): sane(v, f"{path}/{i}")
    elif isinstance(o, float) and not abs(o) < 1e6 or isinstance(o, int) and abs(o) > 10 ** 6: raise Problem(f"{path}: {o} is out of range")


_built: dict = {}                                                              # the last few models, by content


def model(spec, pics, detail=.7):
    """-> (GLB bytes, seconds, triangles). Errors are told in terms of the format."""
    import character
    k = hash((json.dumps(spec, sort_keys=True), detail, tuple((v, p.shape, p.tobytes()) for v, p in pics.items())))
    if k in _built: return _built[k]
    sane(spec); t = time.time()
    try: s = character.build(copy.deepcopy(spec), pics, detail)
    except (KeyError, IndexError, ValueError, TypeError, ZeroDivisionError, StopIteration, RuntimeError, FloatingPointError) as err:
        at = [f for f in traceback.extract_tb(err.__traceback__) if Path(f.filename).parent == HERE]
        raise Problem(f"this does not build: {type(err).__name__}: {err}" + (f" (in {Path(at[-1].filename).name}, {at[-1].name}: {at[-1].line[:120]})" if at else ""))
    import numpy as np
    if not all(np.isfinite(m["V"]).all() for m in s.items): raise Problem("this builds a part with impossible positions: " + ", ".join(sorted({m["name"] for m in s.items if not np.isfinite(m["V"]).all()})))
    while len(_built) > 5: _built.pop(next(iter(_built)))
    _built[k] = (s.glb(), round(time.time() - t, 1), sum(len(m["F"]) for m in s.items)); return _built[k]


# ---------------------------------------------------------------- the tools
def do_list():
    out = []
    for kind, r in (("example", HERE / "characters"), ("yours", HOME)):
        for f in sorted(r.glob("*/character.json")):
            s = json.loads(f.read_text("utf8")); out.append(f"{f.parent.name} ({kind}, {s['kind']}): " + ", ".join(p["name"] for p in s["clothes"]["parts"] if not p.get("guide")))
    return ["\n".join(out) + "\n\n" + GUIDE]


_nets: dict = {}


def nets(rgb):
    """Cutout networks, only needed for pictures without transparency."""
    import numpy as np
    os.environ.setdefault("U2NET_HOME", str(HERE / "models" / "u2net")); out = []
    for n in ("isnet-anime", "isnet-general-use"):
        if not (Path(os.environ["U2NET_HOME"]) / f"{n}.onnx").exists(): continue
        if n not in _nets:
            from rembg import new_session
            _nets[n] = new_session(n, providers=["CPUExecutionProvider"])
        out.append(np.asarray(_nets[n].predict(rgb)[0].convert("L").resize(rgb.size)))
    if not out: raise Problem("give pictures with a transparent background, or run download_models.py for the cutout networks")
    return out


def box_of(a):
    import numpy as np
    ys, xs = np.nonzero(a[..., 3] > 127); return xs.min(), xs.max(), ys.min(), ys.max()


def do_new(name, example, front=None, back=None, side=None):
    import intake
    import numpy as np
    from PIL import Image, ImageOps
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name): raise Problem("name: letters, digits, - and _ only")
    d = HOME / name
    if d.exists() or (HERE / "characters" / name).exists(): raise Problem(f"{name} exists already")
    src = folder(example); spec = json.loads((src / "character.json").read_text("utf8")); files = {"front": front, "back": back, "side": side}; done = {}
    if not front and (back or side): raise Problem("front is missing")
    if front:
        ref = {v: np.asarray(Image.open(src / f"{v}.png").convert("RGBA")) for v in files if (src / f"{v}.png").exists()}; a = ref["front"]; x0, x1, y0, y1 = box_of(a)
        for v, f in files.items():
            if not f: continue
            p = Path(f).expanduser()
            if not p.is_file(): raise Problem(f"{v}: no file {f}")
            try: im = ImageOps.exif_transpose(Image.open(p)); im.load()
            except (OSError, ValueError, Image.DecompressionBombError) as err: raise Problem(f"{v}: not an image ({err})")
            im.thumbnail((2400, 2400)); c, _ = intake.cutout(im, nets); bx = box_of(c); k = (y1 - y0) / (bx[3] - bx[2])       # as tall as the example, feet and middle in the same place
            fig = Image.fromarray(c[bx[2]:bx[3] + 1, bx[0]:bx[1] + 1]); fig = fig.resize((max(1, round(fig.width * k)), y1 - y0 + 1), Image.LANCZOS)
            half = max(spec["center"], a.shape[1] - spec["center"], fig.width // 2 + 20) if v != "side" else fig.width // 2 + 20
            mid = spec["center"] if v == "front" else half; out = Image.new("RGBA", (max(int(mid + half), fig.width), a.shape[0]), (255, 255, 255, 0)); out.paste(fig, (round(mid - fig.width / 2), y0)); done[v] = out
        for q in ("doubt", "blank", "hide"): spec["drawing"].pop(q, None)          # these belonged to the example's drawing
    else:
        done = {v: Image.open(src / f"{v}.png") for v in files if (src / f"{v}.png").exists()}
    d.mkdir(parents=True)
    for v, im in done.items(): im.save(d / f"{v}.png")
    save(d, spec)
    return [f"{name}: copy of {example}" + (f" with your drawing ({', '.join(done)}), scaled to its height. The numbers still are the example's: look, then edit." if front else ", drawing included.")] + do_look(name)


def ruler(im, x0, y0, k, step):
    from PIL import ImageDraw
    g = ImageDraw.Draw(im, "RGBA"); x = -(-x0 // step) * step
    while (x - x0) * k < im.width:
        g.line([((x - x0) * k, 0), ((x - x0) * k, im.height)], fill=(0, 0, 0, 70)); g.text(((x - x0) * k + 2, 1), str(int(x)), fill=(0, 0, 0, 255), font_size=13); x += step
    y = -(-y0 // step) * step
    while (y - y0) * k < im.height:
        g.line([(0, (y - y0) * k), (im.width, (y - y0) * k)], fill=(0, 0, 0, 70)); g.text((2, (y - y0) * k + 1), str(int(y)), fill=(0, 0, 0, 255), font_size=13); y += step
    return im


def do_look(name, view=0, y0=None, y1=None, clay=False):
    import preview
    from PIL import Image
    spec, _ = load(name); d = folder(name); foot, cx = spec["foot"], spec["center"]; pics = load(name)[1]; top = box_of(pics["front"])[2] if pics else foot - 1100
    y0, y1 = (top - 25 if y0 is None else float(y0)), (foot + 25 if y1 is None else float(y1)); view = int(view) % 360
    if not 10 <= y1 - y0 <= 5000: raise Problem("y1 must be at least 10 more than y0")
    m = spec.get("m_per_px") or spec["head"]["m_per_px"]; h = (y1 - y0); px = 700; b, sec, tri = model(spec, pics)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        f = Path(t) / "m.glb"; f.write_bytes(b)
        try: shot = preview.shoot([(f, bool(clay), -view if view != 180 else 180, (foot - (y0 + y1) / 2) * m, h * m)])[0]
        except (RuntimeError, OSError) as err: raise Problem(f"no picture: {err}")
    which = {0: "front", 180: "back", 90: "side"}.get(view, "front"); p = d / f"{which}.png"; out = Image.new("RGB", (px * 2 + 8, px), (138, 143, 152)); k = px / h; step = next(s for s in (5, 10, 20, 50, 100, 200, 500, 1000) if s * k >= 45)
    if p.exists():
        a = Image.open(p).convert("RGBA"); bx = a.getchannel("A").getbbox(); mid = cx if which == "front" else (bx[0] + bx[2]) / 2; x0 = mid - h / 2
        a = a.transform((px, px), Image.Transform.AFFINE, (1 / k, 0, x0, 0, 1 / k, y0), Image.Resampling.BICUBIC); s = Image.new("RGB", (px, px), (200, 203, 208)); s.paste(a, mask=a.getchannel("A")); out.paste(ruler(s, x0, y0, k, step), (0, 0))
    out.paste(ruler(shot.resize((px, px)), cx - h / 2, y0, k, step), (px + 8, 0)); o = io.BytesIO(); out.save(o, "JPEG", quality=88)
    note = "" if view in (0, 180, 90) else " The drawing shown is the front."
    if view: note += " x on the ruler is only true for the front."
    if not p.exists(): note += f" There is no {which} drawing."
    return [f"left: drawing, right: model, {view} degrees, y {y0:.0f} to {y1:.0f}. Built in {sec} s, {tri:,} triangles.{note}", o.getvalue()]


def do_colours(name, boxes, view="front"):
    import drawn
    import numpy as np
    _, _ = load(name); p = folder(name) / f"{view}.png"
    if view not in ("front", "side", "back") or not p.exists(): raise Problem(f"there is no {view} drawing")
    from PIL import Image
    a = np.asarray(Image.open(p).convert("RGBA")); out = []
    for b in boxes[:40]:
        if len(b) != 4: raise Problem("a box is [x0, y0, x1, y1]")
        x0, y0, x1, y1 = (int(round(v)) for v in b); c = a[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]; m = c[..., 3] > 200 if c.size else np.zeros((0, 0), bool)
        if m.sum() < 4: out.append(f"{b}: nothing of the figure in here"); continue
        q, s = drawn.means(c[..., :3][m].astype(np.float32), min(4, int(m.sum()))); xs = np.flatnonzero(m.any(0)) + max(x0, 0)
        out.append(f"{b}: " + ", ".join(f"[{', '.join(str(int(v)) for v in q[i])}] {s[i]:.0%}" for i in np.argsort(-s) if s[i] > .03) + f"; figure from x {xs[0]} to {xs[-1]}")
    return ["\n".join(out)]


def do_read(name, path=""):
    spec, _ = load(name); o = walk(spec, path)
    if path: return [text(o)]
    short = {k: (list(v) if isinstance(v, dict) else v) for k, v in spec.items()}; short["head/hair/rows"] = [r["name"] for r in spec["head"].get("hair", {}).get("rows", [])]
    short["clothes/parts"] = [f"{p['name']} ({p['kind']})" for p in spec["clothes"]["parts"]]; short["clothes/strings"] = [q["name"] for q in spec["clothes"].get("strings", [])]; return [text(short)]


def do_edit(name, changes):
    d = folder(name, own=True); spec, pics = load(name); new = copy.deepcopy(spec)
    if isinstance(changes, dict): changes = [changes]
    if not changes: raise Problem("no changes")
    for c in changes: change(new, c)
    _, sec, tri = model(new, pics); save(d, new)
    return [f"{len(changes)} change(s) saved, builds in {sec} s, {tri:,} triangles. Look at it."]


def do_undo(name):
    d = folder(name, own=True); h = sorted((d / "history").glob("*.json"), key=lambda p: int(p.stem))
    if not h: raise Problem("nothing to take back")
    os.replace(h[-1], d / "character.json"); return ["the last edit is taken back"]


def do_export(name, to=None, detail=.7, overwrite=False):
    spec, pics = load(name); p = Path(to).expanduser() if to else (HOME / name if (HOME / name).exists() else HOME) / f"{name}.glb"
    if not p.is_absolute() or p.suffix.lower() != ".glb": raise Problem("to: a full path that ends in .glb")
    if p.exists() and to and not overwrite: raise Problem(f"{p} exists; overwrite: true replaces it")
    if not .4 <= detail <= 1: raise Problem("detail: 0.4 to 1")
    b, _, tri = model(spec, pics, detail); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b); return [f"{p} ({len(b) / 1e6:.1f} MB, {tri:,} triangles with outlines)"]


# ---------------------------------------------------------------- MCP
def schema(): return [{"name": n, "description": d, "inputSchema": {"type": "object", "properties": p, "required": r, "additionalProperties": False}, "annotations": {"readOnlyHint": n in READ_ONLY, "destructiveHint": n == "export", "openWorldHint": False}} for n, d, p, r in TOOLS]


def call(name: str, args: dict) -> dict:
    """Runs one tool -> MCP result. Also used without MCP, by qwen_character.py."""
    tool = next((t for t in TOOLS if t[0] == name), None)
    try:
        if not tool: raise Problem(f"no tool {name}")
        if bad := set(args) - set(tool[2]): raise Problem(f"unknown: {', '.join(bad)}. {name} takes {', '.join(tool[2])}")
        if miss := [r for r in tool[3] if r not in args]: raise Problem(f"missing: {', '.join(miss)}")
        out = globals()["do_" + name](**args)
        return {"content": [{"type": "text", "text": o} if isinstance(o, str) else {"type": "image", "data": base64.b64encode(o).decode(), "mimeType": "image/jpeg"} for o in out]}
    except Problem as err:
        return {"content": [{"type": "text", "text": str(err)}], "isError": True}
    except Exception as err:
        traceback.print_exc(); return {"content": [{"type": "text", "text": f"{type(err).__name__}: {err}"}], "isError": True}


def answer(q: dict):
    m, p = q.get("method"), q.get("params") or {}
    if m == "initialize":
        v = p.get("protocolVersion"); return {"protocolVersion": v if v in VERSIONS else VERSIONS[0], "capabilities": {"tools": {}}, "serverInfo": {"name": "parts-to-character", "version": "0.1.0"},
                                              "instructions": "3D anime characters and animal people from drawings. Start with list: it explains the format."}
    if m == "ping": return {}
    if m == "tools/list": return {"tools": schema()}
    if m == "tools/call": return call(p.get("name", ""), p.get("arguments") or {})
    raise LookupError(m)


def main():
    out = os.fdopen(os.dup(1), "w", encoding="utf8", newline="\n"); os.dup2(2, 1); sys.stdout = sys.stderr       # nothing else may write to the protocol
    for line in io.TextIOWrapper(sys.stdin.buffer, encoding="utf8"):
        if not line.strip(): continue
        try: q = json.loads(line)
        except ValueError: r = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "not JSON"}}
        else:
            if not isinstance(q, dict) or "id" not in q: continue                # notifications need no answer
            r = {"jsonrpc": "2.0", "id": q["id"]}
            try: r["result"] = answer(q)
            except LookupError as err: r["error"] = {"code": -32601, "message": f"unknown method {err}"}
            except Exception as err: r["error"] = {"code": -32603, "message": repr(err)}
        out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()


if __name__ == "__main__":
    main()
