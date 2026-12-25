# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Whatever picture comes in -> clean views for sculpt.py.

  * cut the subject out: the file's own transparency, else a plain background read directly, helped by
    two segmentation nets (one trained on anime, one on everything);
  * notice a turnaround sheet (the same subject two to five times side by side), take it apart and say
    which figure is the front, the side and the back;
  * crop to the subject, so that a small figure in a large picture still gets the depth and normal
    nets' full resolution.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from PIL import Image, ImageOps

MAX_SIDE, MIN_SIDE = 1408, 1024        # longest side of a cropped view, in pixels
WORK = 2400                            # larger pictures are reduced to this before anything else


# ------------------------------------------------------------------ cutting out
def own_alpha(img: Image.Image) -> np.ndarray | None:
    """The file's transparency, if it really cuts something out."""
    if img.mode not in ("RGBA", "LA", "PA") and "transparency" not in img.info:
        return None
    a = np.asarray(img.convert("RGBA"))[..., 3]
    clear, solid = (a < 20).mean(), (a > 200).mean()
    return a if clear > 0.02 and solid > 0.005 else None


def plain_background(rgb: np.ndarray):
    """-> (colour, noise) when the picture's border is one colour, else None."""
    h, w = rgb.shape[:2]
    k = max(2, min(h, w) // 100)
    b = np.concatenate([rgb[:k].reshape(-1, 3), rgb[:, :k].reshape(-1, 3), rgb[:, -k:].reshape(-1, 3),
                        rgb[-k:].reshape(-1, 3)]).astype(np.float32)
    c = np.median(b, 0)
    d = np.abs(b - c).max(1)
    if (d < 14).mean() < 0.86:                                          # a cropped subject may touch the border
        return None
    return c, float(np.percentile(d[d < 14], 95))


def _iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def cut_plain(rgb: np.ndarray, bg, nets: list[np.ndarray]) -> np.ndarray:
    """A plain background gives exact outlines and small holes, the nets know a white shirt from white
    paper and a cast shadow from the subject. -> alpha"""
    colour, noise = bg
    diff = np.abs(rgb.astype(np.float32) - colour).max(-1)
    tol = max(10.0, 2.5 * noise + 6)
    like = diff < tol
    lab, _ = ndi.label(like)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    outside = np.isin(lab, edge[edge > 0])
    fg = ~outside
    best = max(nets, key=lambda n: _iou(n > 127, fg)) if nets else None
    if best is None or _iou(best > 127, fg) < 0.3:                      # the nets lost the subject
        best = None
    if best is not None:
        net = best > 127
        r = max(2, round(0.004 * max(fg.shape)))
        # background-coloured patches enclosed by the subject: holes, unless a net sees something there
        holes = like & ~outside
        hl, n = ndi.label(holes)
        if n:
            idx = np.arange(1, n + 1)
            size, seen = ndi.sum(holes, hl, idx), ndi.mean(net, hl, idx)
            fg &= ~np.isin(hl, idx[(size > r * r) & (seen < 0.5)])
        # greys only a little off the background that every net rejects: shadow or paper texture
        chroma = np.ptp(rgb.astype(np.float32) - colour, axis=-1)
        nothing = ndi.binary_dilation(np.any([n > 60 for n in nets], 0), iterations=r)
        fg &= ~((diff < 110) & (chroma < 18) & ~nothing)
        # background-coloured parts of the subject the flood ran into
        fg |= ndi.binary_erosion(net, iterations=r) & (ndi.uniform_filter(best.astype(np.float32), 2 * r + 1) > 240)
        fg = ndi.binary_opening(fg, iterations=1) | (fg & net)
    # soft edge: how far the pixel's colour is from the paper, next to the outline only
    a = fg.astype(np.float32)
    rim = fg & ~ndi.binary_erosion(fg)
    a[rim] = np.clip(diff[rim] / 90.0, 0.55, 1)
    return (a * 255).astype(np.uint8)


def _tidy(alpha: np.ndarray) -> np.ndarray:
    """Drop specks; close pinholes."""
    m = alpha > 127
    lab, n = ndi.label(m, np.ones((3, 3)))
    if not n:
        raise ValueError("이미지에서 대상을 찾지 못했어요. 배경과 구분되는 이미지를 넣어 주세요.")
    size = np.bincount(lab.ravel()); size[0] = 0
    out = np.where(size[lab] >= 0.004 * size.max(), alpha, 0)
    hl, k = ndi.label(out <= 127)
    if k:
        hs = np.bincount(hl.ravel())
        out = np.where((hl > 0) & (hs[hl] < 2e-5 * m.size) & (out <= 127), 255, out)
    return out.astype(np.uint8)


def cutout(img: Image.Image, nets) -> tuple[np.ndarray, str]:
    """nets: function(rgb image) -> list of alpha maps. -> (RGBA, how it was done)"""
    a = own_alpha(img)
    if a is not None:
        return np.dstack([np.asarray(img.convert("RGBA"))[..., :3], _tidy(a)]), "alpha"
    pic = img.convert("RGB")
    rgb = np.asarray(pic)
    maps = nets(pic)
    bg = plain_background(rgb)
    if bg is not None:
        a, how = cut_plain(rgb, bg, maps), "plain background"
    else:
        # the surer net: few half-transparent pixels, something found, not the whole picture
        def sure(n):
            f = n / 255.0
            area = (f > 0.5).mean()
            soft = (np.minimum(f, 1 - f).sum()) / max((f > 0.5).sum(), 1)
            return -soft - (1.0 if area < 0.01 or area > 0.97 else 0.0)
        a, how = max(maps, key=sure), "segmentation"
    return np.dstack([rgb, _tidy(a)]), how


# ------------------------------------------------------------------ turnaround sheets
def _norm(m: np.ndarray, n: int = 160) -> np.ndarray:
    r, c = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    k = (r[-1] + 1 - r[0]) / n
    cx = (c[0] + c[-1] + 1) / 2
    gy, gx = np.mgrid[0:n, -n:n]
    return ndi.map_coordinates(m.astype(np.float32), [r[0] + gy * k, cx + gx * k], order=1) > 0.5


def _colours(rgba: np.ndarray) -> np.ndarray:
    m = rgba[..., 3] > 127
    q = (rgba[..., :3][m] // 43).astype(int)
    h = np.bincount(q[:, 0] * 36 + q[:, 1] * 6 + q[:, 2], minlength=216).astype(np.float64)
    h = ndi.gaussian_filter(h.reshape(6, 6, 6), 0.6).ravel()
    return h / max(h.sum(), 1)


def split_sheet(rgba: np.ndarray) -> list[np.ndarray]:
    """The figures of a turnaround sheet from left to right, or the picture itself."""
    m = rgba[..., 3] > 127
    cols = m.sum(0) > max(1, 0.002 * m.shape[0])
    lab, n = ndi.label(cols)
    parts = []

    def box(a, b):
        r = np.nonzero(m[:, a:b].any(1))[0]
        return a, b, r[0], r[-1] + 1

    def add(a, b):
        # figures drawn so close that they touch: cut at the thinnest column, if both sides are whole
        # figures (an arm or a tail that is cut off is not as tall as the rest)
        _, _, t, e = box(a, b)
        if b - a > 0.75 * (e - t):
            fill = ndi.uniform_filter1d(m[:, a:b].sum(0).astype(np.float32), 5)
            q = (b - a) // 5
            x = a + q + int(fill[q:-q].argmin())
            p, s = box(a, x), box(x, b)
            if fill[x - a] < 0.42 * fill.max() and min(p[3] - p[2], s[3] - s[2]) > 0.88 * (e - t):
                add(a, x); add(x, b)
                return
        parts.append(box(a, b))
    for i in range(1, n + 1):
        c = np.nonzero(lab == i)[0]
        add(int(c[0]), int(c[-1]) + 1)
    tall = max(p[3] - p[2] for p in parts)
    parts = [p for p in parts if p[3] - p[2] > 0.25 * tall]             # captions, colour swatches
    if not 2 <= len(parts) <= 5:
        return [rgba]
    hs = [p[3] - p[2] for p in parts]
    feet = [p[3] for p in parts]
    if min(hs) < 0.85 * tall or np.ptp(feet) > 0.12 * tall:
        return [rgba]
    out = []
    for l, r, _, _ in parts:
        one = rgba.copy()
        one[:, :l, 3] = 0; one[:, r:, 3] = 0
        out.append(one)
    h = [_colours(o) for o in out]
    if min(np.minimum(h[0], x).sum() for x in h[1:]) < 0.55:            # different things side by side
        return [rgba]
    return out


def name_views(figs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Which figure is the front, side and back. The back's outline is the front's in a mirror; the
    side's is not. Of that pair the left one is taken as the front, as sheets are drawn."""
    if len(figs) == 1:
        return {"front": figs[0]}
    n = [_norm(f[..., 3] > 127) for f in figs]
    pairs = {(i, j): _iou(n[i], n[j][:, ::-1]) for i in range(len(n)) for j in range(i + 1, len(n))
             if i == 0 or len(n) == 3}                                  # two side views mirror each other too
    (f, b), best = max(pairs.items(), key=lambda kv: kv[1])
    if len(figs) == 2:
        return {"front": figs[0], "back" if best > 0.8 else "side": figs[1]}
    out = {"front": figs[f], "back": figs[b]}
    rest = [i for i in range(len(n)) if i not in (f, b)]
    out["side"] = figs[min(rest, key=lambda i: _iou(n[f], n[i]))]       # a 3/4 view is more like the front
    return out


# ------------------------------------------------------------------ cropping
def crop(rgba: np.ndarray, plain: bool) -> tuple[np.ndarray, Image.Image]:
    """-> (RGBA cropped to the subject and scaled, the picture for the nets: on white, or as it was)."""
    m = rgba[..., 3] > 127
    r, c = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    h, w = r[-1] + 1 - r[0], c[-1] + 1 - c[0]
    pad = int(0.07 * max(h, w)) + 2
    t, l, hh, ww = r[0] - pad, c[0] - pad, h + 2 * pad, w + 2 * pad
    out = np.zeros((hh, ww, 4), np.uint8)
    out[..., :3] = 255
    y0, x0, y1, x1 = max(t, 0), max(l, 0), min(t + hh, rgba.shape[0]), min(l + ww, rgba.shape[1])
    out[y0 - t:y1 - t, x0 - l:x1 - l] = rgba[y0:y1, x0:x1]
    k = float(np.clip(1.0, MIN_SIDE / max(hh, ww), MAX_SIDE / max(hh, ww)))
    size = (max(1, round(ww * k)), max(1, round(hh * k)))
    col = Image.fromarray(out[..., :3]).resize(size, Image.LANCZOS)
    alp = Image.fromarray(out[..., 3]).resize(size, Image.LANCZOS)
    pic = col
    if plain:
        pic = Image.new("RGB", size, (255, 255, 255))
        pic.paste(col, mask=alp)
    return np.dstack([np.asarray(col), np.asarray(alp)]), pic


def views_from(images: list[Image.Image], nets):
    """One picture (a single view or a sheet) or several (one view each).
    -> ({view: (rgba, picture for the nets)}, notes)"""
    figs, how = [], []
    for img in images:
        img = ImageOps.exif_transpose(img)
        k = WORK / max(img.size)
        if k < 1:
            if img.mode == "P":
                img = img.convert("RGBA" if "transparency" in img.info else "RGB")
            img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
        rgba, h = cutout(img, nets)
        parts = split_sheet(rgba) if len(images) == 1 else [rgba]
        figs += parts
        how += [h] * len(parts)
    figs, how = figs[:5], how[:5]
    named = name_views(figs)
    plain = {id(f): h != "segmentation" for f, h in zip(figs, how)}
    return {v: crop(f, plain[id(f)]) for v, f in named.items()}, sorted(set(how))
