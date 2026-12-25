# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Characters built from separate parts: a folder in characters/ (character.json, front.png, back.png) -> one GLB.

    python character.py silver                 build characters/silver -> output/characters/silver.glb
    python character.py all --preview          build all of them, with a turnaround picture next to each
    python character.py cat --detail 1         finer cloth (more triangles)

character.json holds measured numbers (in pixels of front.png) and choices, no code: kind (human | animal), head, clothes,
and drawing (which parts take the pixels of the pictures). A person or a model can edit it and build again."""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

import animal
import drawn
import outfit
import template_head as TH

HERE = Path(__file__).resolve().parent
FOLDER = HERE / "characters"
DETAIL = .7


def names() -> list[str]:
    return sorted(p.parent.name for p in FOLDER.glob("*/character.json"))


def load(folder: Path):
    pics = {v: np.asarray(Image.open(folder / f"{v}.png").convert("RGBA")) for v in ("front", "back") if (folder / f"{v}.png").exists()}
    return json.loads((folder / "character.json").read_text("utf8")), pics


def coarser(clothes: dict, k: float) -> dict:
    """The cloth grids with k times as many rows and columns; what is counted in grid cells follows."""
    c = copy.deepcopy(clothes)
    for p in c["parts"]:
        if "res" in p and min(p["res"]) >= 48:                            # small things are coarse already
            p["res"] = [max(8, int(round(r * k / 2)) * 2) for r in p["res"]]
            if p.get("crease"): p["crease"] *= k
            if p.get("border"): p["border"] = [*p["border"][:3], max(1, round(p["border"][3] * k))]
    return c


def build(spec: dict, pics: dict, detail: float = DETAIL) -> TH.Scene:
    TH.WHITE = spec["white"]; cx, foot = spec["center"], spec["foot"]; clothes = coarser(spec["clothes"], detail); vrm = TH.Vrm()
    if spec["kind"] == "animal":
        s = TH.Scene(spec["m_per_px"], [cx, foot, spec["depth"]])
        animal.head(s, spec["head"]); outfit.dress(s, clothes, vrm); animal.paws(s, clothes["paws"], cx); animal.feet(s, clothes["feet"], cx)
        for f in clothes["fur"]:
            animal.tufts(s, f["name"], animal.Surface.of(s, f["on"]), f["rows"], cx, f["color"])
    else:
        s = TH.build(spec["head"]); outfit.dress(s, clothes, vrm)
    if pics:
        drawn.project(s, pics, cx, foot, **spec["drawing"])
    return s


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name", help="a folder in characters/, a path, or all"); a.add_argument("--out", type=Path)
    a.add_argument("--detail", type=float, default=DETAIL); a.add_argument("--preview", action="store_true", help="needs Chrome, Edge or Chromium")
    q = a.parse_args(); out = q.out or Path(os.environ.get("STUDIO_OUTPUT") or HERE / "output") / "characters"; out.mkdir(parents=True, exist_ok=True)
    for n in names() if q.name == "all" else [q.name]:
        folder = FOLDER / n if (FOLDER / n).exists() else Path(n)
        t = time.time(); s = build(*load(folder), q.detail); b = s.glb(); f = out / f"{folder.name}.glb"; f.write_bytes(b)
        tri = sum(len(m["F"]) for m in s.items); line = sum(len(m["F"]) for m in s.items if m["name"].endswith("_line"))
        print(f"{f}  {len(b) / 1e6:.1f} MB, {tri - line:,} triangles + {line:,} for outlines, {time.time() - t:.1f} s", flush=True)
        if q.preview:
            import preview
            im = preview.shoot([(f, c, y, .8, 1.72) for c in (False, True) for y in (0, -40, -90, 180)])
            preview.sheet([im[:4], im[4:]], 600).save(f.with_suffix(".png")); print(f.with_suffix(".png"), flush=True)


if __name__ == "__main__":
    main()
