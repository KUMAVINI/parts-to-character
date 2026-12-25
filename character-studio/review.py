# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Review and correct a block model with a local vision-language model (Qwen4-35B-A3B on Basalt, Strata or
llama.cpp, see engines.py, or any OpenAI-compatible server that reads images).

The model never writes geometry. Each round:
  1. it looks at the design images and a render of the current model and names the problems,
     choosing up to three changes from a fixed menu of builder settings (MENU);
  2. every proposed variant is built and rendered;
  3. it sees all of them side by side, labelled, and picks the one closest to the design.
A small model judging "which of these looks right" is much more reliable than one inventing numbers,
and the menu keeps every step inside ranges the builder handles. Everything runs locally.

Server: the one engines.py started, else http://127.0.0.1:8080/v1; QWEN_URL and QWEN_MODEL override it.
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.request
from dataclasses import asdict, replace

from PIL import Image, ImageDraw

import engines
from blocks import BlockParams, block_mesh, build_blocks
from render import render

# name: (description shown to the model, allowed values)
MENU = {
    "smooth": ("surface smoothing in blocks: higher = smoother, rounder, loses small details",
               [0.4, 0.6, 0.9, 1.2, 1.6]),
    "min_thickness": ("minimum thickness (m) of thin parts like hair sheets and skirt edges",
                      [0.02, 0.03, 0.04, 0.06, 0.08]),
    "coverage": ("how much of a block must be inside the outline: lower = fatter outline, higher = slimmer",
                 [0.25, 0.3, 0.4, 0.5, 0.6]),
    "max_offset": ("how far (m) clothes and hair may stand off the body (with a body only)",
                   [0.06, 0.09, 0.12, 0.16, 0.2]),
    "use_body": ("use the reference human body (only for human characters)", [True, False]),
}


def _b64(im: Image.Image, maxw: int = 1400) -> str:
    im = im.convert("RGB")
    if im.width > maxw:
        im = im.resize((maxw, int(im.height * maxw / im.width)))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(text: str, images: list, max_tokens: int = 1200) -> str:
    content = [{"type": "text", "text": text}] + [
        {"type": "image_url", "image_url": {"url": _b64(im)}} for im in images]
    url, model = engines.endpoint()
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": "low"}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=900).read())
    return out["choices"][0]["message"].get("content") or ""


def available() -> bool:
    """True once the model is loaded, not only the server started."""
    return bool((engines.ready(engines.endpoint()[0]) or {}).get("ready"))


def _json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


ANGLES = (0, 90, 180, 45, 135)        # the first three face the design's front, side and back views
DESIGN_AT = {0: "front", 90: "side", 180: "back", 45: "front3q", 135: "back3q"}
TILE = 320


def _panel(views: dict, v: str) -> Image.Image:
    """One design view on grey, fitted into a render tile (same height and framing)."""
    w = int(TILE * 0.75)
    out = Image.new("RGB", (w, TILE), (45, 45, 45))
    if v in views:
        rgba = Image.fromarray(views[v]["rgba"])
        bg = Image.new("RGB", rgba.size, (45, 45, 45))
        bg.paste(rgba, mask=rgba.split()[3])
        im = bg.resize((int(bg.width * TILE / bg.height), TILE))
        out.paste(im, ((w - im.width) // 2, 0))
    return out


def _front(views: dict) -> Image.Image:
    rgba = Image.fromarray(views["front"]["rgba"])
    bg = Image.new("RGB", rgba.size, (45, 45, 45))
    bg.paste(rgba, mask=rgba.split()[3])
    return bg


def _paired(views: dict, shots: list) -> Image.Image:
    """Top row: the design views; below, one row per candidate at the same angles (0 = front,
    90 = side, 180 = back, then 45 and 135 with no design view above them), labelled A, B, C ..."""
    rows = [("design", Image.new("RGB", shots[0].size, (45, 45, 45)))]
    x = 0
    for ang in ANGLES:
        t = _panel(views, DESIGN_AT[ang])
        rows[0][1].paste(t, (x, 0)); x += t.width
    rows += [(chr(65 + i), sh) for i, sh in enumerate(shots)]
    w = max(r.width for _, r in rows)
    out = Image.new("RGB", (w + 70, sum(r.height for _, r in rows)), (20, 20, 20))
    d = ImageDraw.Draw(out)
    y = 0
    for name, r in rows:
        out.paste(r, (70, y))
        d.rectangle([0, y, 66, y + r.height - 1], fill=(240, 240, 240))
        d.text((8, y + r.height // 2 - 6), name, fill=(0, 0, 0))
        y += r.height
    return out


DEPTHS = [0.75, 0.85, 1.15, 1.3]


def _menu_text(p: BlockParams) -> str:
    cur = asdict(p)
    lines = [f'- "{k}": {d} (now {json.dumps(cur[k])}; allowed {json.dumps(vals)})' for k, (d, vals) in MENU.items()]
    lines.append('- "regions": a list of local thickness edits, each {"box": [x0, y0, x1, y1], "depth": one of '
                 f'{DEPTHS}}}. The box is drawn on Image 1 (the front design) in 0..1000 of its width and height; '
                 'depth scales the front-to-back thickness there (1.3 = thicker, 0.75 = thinner). Use it for one '
                 f'part only (hair, a sleeve, a tail ...). Current edits: {json.dumps(cur["regions"])}')
    return "\n".join(lines)


def _regions(v) -> list:
    out = []
    for r in v if isinstance(v, list) else []:
        try:
            x0, y0, x1, y1 = [float(t) for t in r["box"]]
            dp = float(r["depth"])
        except (KeyError, TypeError, ValueError):
            continue
        dp = min(DEPTHS, key=lambda a: abs(a - dp))
        if 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000:
            out.append({"box": [round(x0), round(y0), round(x1), round(y1)], "depth": dp})
    return out[:3]


def propose(views: dict, shot: Image.Image, p: BlockParams, body_ok: bool) -> dict:
    text = (
        "You check a 3D character model made of many small cubes against its design.\n"
        "Image 1: the front design. Image 2: top row 'design' = the design's front, side and back views; "
        "row 'A' = the current model at the SAME angles directly below them (front, side, back), then two "
        "diagonal views with no design above them. Compare each model view with the design view above it.\n"
        "Only judge the 3D SHAPE (outline, thickness, roundness, volume), not colours or texture, "
        "and only things you can actually see in both images.\n"
        "Settings you may change, one value each from its allowed list:\n" + _menu_text(p) + "\n"
        + ("" if body_ok else 'Do not propose "use_body": true.\n') +
        'Answer with JSON only: {"problems": ["short", ...], "score": 1-10 (how close the shape is to the '
        'design), "variants": [{"setting": value, ...}, ...]} with up to 3 variants, each changing 1 or 2 '
        "settings (a regions list counts as one), the most promising first. Prefer a regions edit when only "
        "one part is wrong.")
    j = _json(ask(text, [_front(views), _paired(views, [shot])])) or {}
    variants = []
    for v in j.get("variants") or []:
        if not isinstance(v, dict):
            continue
        ch = {}
        for k, val in v.items():
            if k not in MENU:
                continue
            allowed = MENU[k][1]
            if isinstance(allowed[0], bool):
                val = val if isinstance(val, bool) else None
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                val = min(allowed, key=lambda a: abs(a - val))       # snap to the nearest allowed value
            else:
                val = None
            if val is not None and val != getattr(p, k):
                ch[k] = val
        reg = _regions(v.get("regions"))
        if reg:
            ch["regions"] = list(p.regions) + reg
        if not body_ok:
            ch.pop("use_body", None)
        if ch and ch not in variants:
            variants.append(ch)
    return {"problems": j.get("problems") or [], "score": j.get("score"), "variants": variants[:3]}


def pick(views: dict, shots: list[Image.Image]) -> tuple[int, str]:
    labels = ", ".join(chr(65 + i) for i in range(len(shots)))
    text = (
        "The top row ('design') shows a character's design from the front, the side and the back. Each row "
        f"below, labelled {labels} on the left, is a candidate 3D model at the SAME angles directly below the "
        "design views (front, side, back), then two diagonal views. Compare every candidate view with the "
        "design view above it.\n"
        "Which candidate's 3D SHAPE (outline, thickness, roundness, volume from every angle) is closest to "
        'the design and has the fewest artefacts (holes, spikes, stripes, slabs)? Answer with JSON only: '
        '{"best": "A", "why": "short"}')
    j = _json(ask(text, [_paired(views, shots)])) or {}
    best = str(j.get("best", "A")).strip().upper()[:1]
    i = ord(best) - 65 if best.isalpha() else 0
    return (i if 0 <= i < len(shots) else 0), str(j.get("why", ""))


def review_and_fix(body, views: dict, p: BlockParams, rounds: int = 2, log=print):
    """-> (best volume, its stats, its params, a list of what happened each round)."""
    body_ok = body is not None

    def build(params):
        vol, st = build_blocks(body if params.use_body else None, views, params)
        # the design images' framing: the figure is 0.86 of the height, feet at 0.95
        f = getattr(vol, "frame", None) or (body.frame if body is not None else None)
        ih = views["front"]["rgba"].shape[0]
        H, foot = (ih / f.scale, f.foot_v / ih) if f is not None else (None, 0.95)
        shot = render(block_mesh(vol), angles=ANGLES, px=TILE, height=H, foot=foot)
        return vol, st, shot

    # judge at a modest size (four candidates a round), then build the winner at the size asked for
    full = p.resolution
    cur_p = replace(p, resolution=min(full, 256))
    cur_vol, cur_st, cur_shot = build(cur_p)
    history = []
    for r in range(rounds):
        t = time.time()
        prop = propose(views, cur_shot, cur_p, body_ok)
        log(f"round {r + 1}: score {prop['score']}, problems {prop['problems']}, variants {prop['variants']}")
        if not prop["variants"]:
            history.append({"round": r + 1, **prop, "picked": "current", "why": "no changes proposed"})
            break
        cands = [(cur_p, cur_vol, cur_st, cur_shot)]
        for ch in prop["variants"]:
            q = replace(cur_p, **ch)
            vol, st, shot = build(q)
            cands.append((q, vol, st, shot))
        # ask twice, the second time in reverse order: a small model tends to favour a position, so a
        # change is taken only when both answers name the same candidate
        shots = [c[3] for c in cands]
        i, why = pick(views, shots)
        j, _ = pick(views, shots[::-1])
        j = len(shots) - 1 - j
        if i != j:
            why = f"undecided ({chr(65 + i)} then {chr(65 + j)} in reverse order): keeping the current model"
            i = 0
        history.append({"round": r + 1, **prop, "picked": "current" if i == 0 else prop["variants"][i - 1],
                        "why": why, "seconds": round(time.time() - t, 1)})
        log(f"  picked {'current' if i == 0 else prop['variants'][i - 1]}: {why}")
        if i == 0:
            break
        cur_p, cur_vol, cur_st, cur_shot = cands[i]
    if cur_p.resolution != full:
        cur_p = replace(cur_p, resolution=full)
        cur_vol, cur_st = build_blocks(body if cur_p.use_body else None, views, cur_p)
    return cur_vol, cur_st, cur_p, history
