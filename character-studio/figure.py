# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Drawn faces and heads.

An anime face cannot be read off a normal map: large painted eyes look like pits, a nose is one dot
and a mouth one line, so the relief comes out as a skull. But such faces are all built the same way:
a smooth curved mask with a small nose and a chin, under a cap of hair that lies on top of it. This
file finds the face in the picture (by skin colour and shape, no network), and builds that. The eyes
and the mouth stay in the texture, where they belong.

Also here: engraving the drawn lines (folds, strands, seams) into the surface, and a plausible back
for a figure of which only the front was drawn.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi


@dataclass
class Head:
    face: np.ndarray        # (H, W) bool: the face from the hairline to the chin
    neck: np.ndarray        # (H, W) bool: what shows under the chin, down to about a face height
    skin: np.ndarray        # (H, W) bool: skin colours anywhere (ears)
    top: int                # rows: top of the subject, widest row of the face, chin
    cheek: int
    chin: int
    cx: float
    width: float            # of the face, pixels
    half: float             # half width of the head with its hair at the cheeks, pixels


def skin_colours(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.int16)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    return (r > 185) & (r - b >= 5) & (r - b < 125) & (r >= g - 2) & (g >= b - 8) & (r - g < 75)


def _span(row: np.ndarray, x: int):
    """First and last+1 column of the run of True around x."""
    if not row[x]:
        n = np.nonzero(row)[0]
        if not len(n):
            return x, x + 1
        x = int(n[np.abs(n - x).argmin()])
    off = np.nonzero(~row)[0]
    l, r = off[off < x], off[off > x]
    return (int(l[-1]) + 1 if len(l) else 0), (int(r[0]) if len(r) else len(row))


def find_head(rgba: np.ndarray) -> Head | None:
    """The face of a drawn figure seen from the front, or None (animals, objects, masks, back views)."""
    m = rgba[..., 3] > 127
    rows, cols = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    if len(rows) < 64:
        return None
    t, H = int(rows[0]), int(rows[-1] + 1 - rows[0])
    rgb = np.stack([ndi.median_filter(rgba[..., c], 3) for c in range(3)], -1)
    skin = m & skin_colours(rgb)
    lab, n = ndi.label(ndi.binary_opening(skin, iterations=max(2, round(0.0045 * H))))
    if not n:
        return None
    up = m[t:t + max(8, H // 5)]
    axis = float(np.median(np.nonzero(up)[1]))
    best, score = None, 0.0
    for i, s in enumerate(ndi.find_objects(lab), 1):
        area = float((lab[s] == i).sum())
        if area < 0.0015 * H * H or s[0].start > t + 0.36 * H:
            continue
        cx = 0.5 * (s[1].start + s[1].stop)
        off = abs(cx - axis) / max(cols[-1] + 1 - cols[0], 1)
        k = min(area, 0.008 * H * H) * np.exp(-(off / 0.12) ** 2) * np.exp(-((s[0].start - t) / (0.2 * H)) ** 2)
        if k > score:
            best, score = i, k
    if best is None:
        return None
    comp = ndi.binary_closing(np.pad(lab == best, 40), iterations=max(1, round(0.006 * H)))[40:-40, 40:-40]
    ry = np.nonzero(comp.any(1))[0]
    ext = np.array([np.ptp(np.nonzero(comp[y])[0]) + 1 if comp[y].any() else 0 for y in range(m.shape[0])], float)
    ext = ndi.median_filter(ext, 5)
    wide = ext.copy()
    # a neck runs on into bare shoulders: the face is the first bulge from the top
    y0, peak = int(ry[0]), 0.0
    end = int(ry[-1])
    for y in range(y0, end + 1):
        peak = max(peak, wide[y])
        if peak > 0.045 * H and wide[y] < 0.5 * peak:
            end = y
            break
    width = float(np.percentile(wide[y0:end + 1], 95))
    big = np.nonzero(wide[y0:end + 1] > 0.9 * width)[0] + y0
    if not len(big) or width < 0.03 * H:
        return None
    cheek = int(np.median(big))
    xs = np.nonzero(comp[big].any(0))[0]
    cx = 0.5 * (np.percentile(xs, 2) + np.percentile(xs, 98))
    chin = int(min(end + 0.16 * width, m.shape[0] - 1)) if wide[end] > 0.2 * width else end
    tall = chin - y0
    if not 0.35 * width < tall < 2.0 * width:
        return None
    l, r = _span(m[cheek], int(cx))
    half = 0.5 * (r - l)
    if width < 0.9 * half:                                              # a muzzle or a patch of fur
        return None
    half = min(half, 1.05 * width)
    tone = rgb[y0:chin][comp[y0:chin]].astype(np.int16)
    if np.median(tone[:, 0] - tone[:, 2]) < 11:                         # white fur
        return None

    # the hairline as one smooth arc (locks hanging over the face stay in the drawing only)
    W = m.shape[1]
    has = comp[:chin + 1].any(0)
    x0, x1 = int(max(cx - 0.52 * width, 0)), int(min(cx + 0.52 * width, W - 1))
    first = np.where(has, comp[:chin + 1].argmax(0), chin).astype(float)[x0:x1 + 1]
    k = max(3, int(0.3 * width))
    line = ndi.gaussian_filter1d(ndi.percentile_filter(first, 20, size=k, mode="nearest"), 0.1 * width, mode="nearest")
    line = 0.5 * (line + line[::-1])
    gx = np.arange(x0, x1 + 1)
    u = np.abs(gx - cx) / (0.5 * width)
    # jaw: the drawn one where it is separate from the neck, else a chin of the usual shape
    last = (chin - comp[:chin + 1][::-1].argmax(0)).astype(float)[x0:x1 + 1]
    last = np.where(has[x0:x1 + 1], last, line)
    tip = np.where(u < 0.5, chin - (u / 0.5) ** 1.6 * max(chin - end, 0), chin)
    jaw = ndi.gaussian_filter1d(np.minimum(last, tip), 0.012 * width, mode="nearest")
    yy = np.arange(m.shape[0])[:, None]
    face, neck = np.zeros_like(m), np.zeros_like(m)
    face[:, x0:x1 + 1] = (yy >= line) & (yy <= jaw)
    neck[:, x0:x1 + 1] = (yy > jaw) & (yy < chin + tall)
    face &= m
    neck &= m
    if face.sum() < 0.35 * width * tall:
        return None
    # two eyes: something that is not skin on both sides, less of it between them
    yf, xf = np.nonzero(face & (yy < y0 + 0.75 * tall))
    v, other = (xf - cx) / width, ~skin[yf, xf]
    part = [other[k].mean() if k.any() else 0 for k in ((v < -0.1) & (v > -0.42), (v > 0.1) & (v < 0.42), np.abs(v) < 0.07)]
    if min(part[:2]) < 0.03 or part[2] > 0.8 * max(part[:2]):
        return None
    # and they mirror each other
    a = ndi.gaussian_filter((face & ~skin & (yy < y0 + 0.75 * tall)).astype(np.float32), 0.05 * width)[y0:chin]
    q = np.arange(0.08, 0.45, 0.02) * width
    p, q = a[:, np.clip(cx - q, 0, W - 1).astype(int)].ravel(), a[:, np.clip(cx + q, 0, W - 1).astype(int)].ravel()
    if np.corrcoef(p, q)[0, 1] < 0.35:
        return None
    return Head(face, neck, skin, t, cheek, chin, float(cx), width, float(half))


def smooth01(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def shape_head(head: Head, m: np.ndarray, puff, h_f, h_b, sheet):
    """Replace the head's part of the maps (all in pixels here). puff: sculpt.puff."""
    H, W = m.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    w, chin, cheek = head.width, head.chin, head.cheek
    # below the cheeks the skull goes on as a tube, so the chin is as far forward as the face
    e = m.copy()
    l, r = _span(m[cheek], int(head.cx))
    l, r = max(l, int(head.cx - head.half)), min(r, int(np.ceil(head.cx + head.half)))
    e[cheek + 1:] = False
    e = np.pad(e, ((0, int(2 * head.half)), (0, 0)))
    e[cheek + 1:chin + int(1.5 * head.half), l:r] = True
    R = puff(e)[:H] * 1.08
    down = np.clip((yy - cheek) / max(chin - cheek, 1), 0, 1)
    front = R * (1 - 0.10 * down ** 2)
    ears = ndi.binary_dilation(head.skin & (np.abs(xx - head.cx) > 0.42 * w), iterations=2)
    hair = m & ~head.face & ~ears & ~head.neck
    lift = 0.045 * w * ndi.gaussian_filter(hair.astype(np.float32), 0.012 * w)
    front = front + lift
    # nose: a small ridge, steeper below
    dx, dy = (xx - head.cx) / (0.042 * w), (yy - (chin - 0.29 * w)) / w
    nose = np.exp(-0.5 * dx ** 2 - 0.5 * np.where(dy < 0, dy / 0.07, dy / 0.03) ** 2)
    front = front + 0.032 * w * nose
    # the jaw's edge is round, not cut out of card
    # beside the jaw hang ears and hair, only between them is the neck
    lock = smooth01((np.abs(xx - head.cx) / (0.5 * w) - 0.45) / 0.4)
    open_ = ~m | (head.neck & (lock < 0.5))
    d = ndi.distance_transform_edt(~open_)
    q = np.clip(d / (0.10 * w), 0, 1)
    edge = np.sqrt(np.clip(1 - (1 - q) ** 2, 0, 1))
    k = smooth01((yy - cheek) / (0.25 * w))
    front = front * (1 - k + k * np.maximum(edge, 0.05))
    fade = 1 - smooth01((yy - chin) / (0.45 * w))
    wf = np.where(head.neck, fade * lock, fade) * m
    mid = float(np.median(sheet[m & (yy < chin)]))
    # The jaw line runs from the ears forward to the chin. Seen from the front it is the outline, so the
    # sheet between front and back goes forward with it, and the underside slopes back to the neck.
    u = np.clip((xx - head.cx) / (0.5 * w), -1, 1)
    ahead = 0.5 * R * (1 - u ** 2) * smooth01((yy - cheek) / max(chin - cheek, 1)) * wf * head.face
    ahead = ndi.gaussian_filter(ahead, 0.02 * w)
    h_f = wf * np.maximum(front - ahead, 0.15 * front) + (1 - wf) * h_f
    wb = (1 - smooth01((yy - cheek) / max(chin + 0.3 * w - cheek, 1))) * m
    back = R + 0.045 * w * m
    near = np.clip(ndi.distance_transform_edt(m) / (0.3 * w), 0, 1)
    back = back * (1 - k + k * np.sqrt(1 - (1 - near) ** 2))
    rim = np.clip(ndi.distance_transform_edt(m) / (0.22 * w), 0, 1)
    h_b = wb * back + (1 - wb) * h_b + ahead * np.sqrt(1 - (1 - rim) ** 2)
    ws = np.maximum(wf, wb)
    sheet = ws * mid + (1 - ws) * sheet + ahead
    return np.where(m, h_f, 0), np.where(m, h_b, 0), sheet


def ink(rgba: np.ndarray, size: float) -> np.ndarray:
    """0..1: thin lines darker than both sides of them, as folds, strands and seams are drawn."""
    m = rgba[..., 3] > 127
    lum = rgba[..., :3].astype(np.float32) @ np.array([0.3, 0.59, 0.11], np.float32)
    _, (iy, ix) = ndi.distance_transform_edt(~m, return_indices=True)
    lum = ndi.gaussian_filter(lum[iy, ix], 0.0007 * size)
    r = max(3, int(round(0.007 * size)) | 1)
    line = ndi.grey_closing(lum, size=(r, r)) - lum
    # patterns (nets, knits) are lines everywhere: they are print, not relief
    dense = ndi.uniform_filter((line > 18).astype(np.float32), int(0.03 * size) | 1)
    calm = 1 - smooth01((dense - 0.35) / 0.25)
    inside = smooth01(ndi.distance_transform_edt(m) / (0.006 * size) - 0.6)     # not the outline itself
    return np.clip((line - 10) / 60, 0, 1) * calm * inside


def back_picture(rgba: np.ndarray, head: Head) -> np.ndarray:
    """RGB of the back, still in the front's pixels, for a figure drawn from the front only: the head is
    covered by its own hair, strands kept, and the clothes go on around the body."""
    m = rgba[..., 3] > 127
    H, W = m.shape
    rgb = rgba[..., :3].astype(np.float32)
    hair = m & ~head.skin
    hair[head.chin:] = False
    x0, x1 = int(max(head.cx - 0.5 * head.half * 2, 0)), int(min(head.cx + head.half, W - 1))
    line = np.full(W, np.nan)
    fc = np.nonzero(head.face.any(0))[0]
    line[fc] = head.face.argmax(0)[fc]
    if not len(fc):
        return rgb
    line = np.interp(np.arange(W), fc, line[fc])
    top = np.where(m.any(0), m.argmax(0), 0).astype(float)
    nape = head.chin - 0.12 * head.width
    out = rgb.copy()
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    f = np.clip((yy - top) / np.maximum(nape - top, 1), 0, 1)
    # the hair between crown and hairline, stretched from crown to nape
    sy = top + (0.04 + 0.88 * f) * np.maximum(line - top, 4)
    hy = np.nonzero(hair)
    if len(hy[0]) < 50:
        return rgb
    _, (iy, ix) = ndi.distance_transform_edt(~ndi.binary_erosion(hair, iterations=2), return_indices=True)
    clean = rgb[iy, ix]
    part = np.s_[head.top:head.chin, x0:x1 + 1]
    k = max(3, int(0.05 * head.width) | 1)                              # stray lines would repeat as dirt
    clean[part] = np.stack([ndi.median_filter(clean[part][..., c], (3, k)) for c in range(3)], -1)
    st = np.stack([ndi.map_coordinates(clean[..., c], [sy, xx], order=1, mode="nearest") for c in range(3)], -1)
    near = ndi.binary_dilation(head.face | (head.skin & (yy < head.chin)), iterations=max(2, int(0.03 * head.width)))
    cover = ndi.gaussian_filter((near & (yy < nape)).astype(np.float32), 0.02 * head.width)
    cols = (xx >= x0) & (xx <= x1)
    k = np.where(cols, np.clip(cover * 1.6, 0, 1), 0)[..., None]
    out = out * (1 - k) + st * k
    return out
