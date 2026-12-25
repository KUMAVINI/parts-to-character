# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""The drawing itself on the finished model. Every part gets the pixels of the front and back picture in which that
part, and no other, is what one sees (known from an id render by the Rust side), as a thin see-through layer over its
cel colours. Where the pictures show nothing - sides, insides, under other parts - the cel colours stay."""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from PIL import Image, ImageDraw, ImageFilter

import engine


def group(name, joined=("hair", "fringe")):
    return "hair" if name.startswith(joined) else name


def who(items, names, yaw, w, h, scale, cx, foot):
    """(h, w) -> index into names + 1 of the part in front, 0 = nothing."""
    n = int(np.ceil(np.sqrt(len(names) + 1))); px = 16; tex = np.zeros((n * px, n * px, 3), np.uint8)
    V, N, F, U, b = [], [], [], [], 0
    for i in range(len(names)):
        tex[(i // n) * px:(i // n + 1) * px, (i % n) * px:(i % n + 1) * px] = [i + 1, 0, 0]
    for m in items:
        i = names.index(group(m["name"])); uv = np.array([(i % n + .5) / n, (i // n + .5) / n], np.float32)
        V.append(m["V"]); N.append(m["N"]); F.append(m["F"] + b); b += len(m["V"]); U.append(np.broadcast_to(uv, (len(m["F"]), 3, 2)))
    r = engine.from_mesh(np.concatenate(V), np.concatenate(N), np.concatenate(F), np.concatenate(U), tex).render(yaw, w, h, scale, cx, foot, shade=0)
    return np.where(r[..., 3] > 0, r[..., 0], 0).astype(int)


def extent(rgba):
    ys, xs = np.nonzero(rgba[..., 3] > 127)
    return xs.min(), xs.max(), ys.min(), ys.max()


def means(p, n):
    """k-means colours of p and the share of each."""
    p = p[:: max(1, len(p) // 3000)]; c = p[np.argsort(p.sum(1))[np.linspace(0, len(p) - 1, n).astype(int)]]
    for _ in range(8):
        k = ((p[:, None] - c[None]) ** 2).sum(-1).argmin(1); c = np.stack([p[k == i].mean(0) if (k == i).any() else c[i] for i in range(n)])
    return c, np.bincount(k, minlength=n) / len(p)


def cel(items):
    """The colours the model itself gives a part."""
    out = []
    for m in items:
        c = np.asarray(m["color"], np.float32) * (np.median(m["C"][:, :3], 0) if m["C"] is not None else 1)
        p = np.asarray(m["image"].convert("RGB"), np.float32).reshape(-1, 3) if m["image"] is not None else np.full((1, 3), 255, np.float32)
        q, share = means(p, min(5, len(p))); out.append(q[share > .02] * c)
    return np.concatenate(out)


def far(rgb, pal):
    """Distance of every pixel to the nearest colour of a palette."""
    return np.sqrt(np.stack([((rgb - c) ** 2).sum(-1) for c in pal]).min(0))


def project(S, pics, cx, foot, skip=(), up=2, inset=1, face_on=(.22, .55), bare=(), level=(), hide={}, doubt={}, blank={}, foreign=(), near_border=9, like=46):
    """pics: {front, back: rgba}. skip: parts that keep their own colours (eyes, face, markings ...). hide: {view: parts not
    painted in it}. blank: {view: [polygon]} things in the picture that are
    not there on the model; painted over with what is around them. bare: beginnings of names that get no layer. level: parts whose cel colours do not follow the
    drawing's light and dark by height. doubt: {view: [box]} where a pixel must have a colour of the part, as it
    must everywhere close to a part's border: model and picture never agree there to the pixel. foreign: colours that
    belong to no painted part (lashes)."""
    items = [m for m in S.items if not m["name"].endswith("_line") and m["mode"] == "OPAQUE"]
    names = sorted({group(m["name"]) for m in items}); front = extent(pics["front"]); layers = []; tone = {}; own_colors = {}
    colors = lambda g: own_colors.setdefault(g, cel([m for m in items if group(m["name"]) == g])) if g not in own_colors else own_colors[g]
    for view, yaw, sg in (("front", 0, 1), ("back", 180, -1)):
        if view not in pics:
            continue
        a = pics[view]; h, w = a.shape[:2]; e = extent(a); k = (e[3] - e[2]) / (front[3] - front[2])          # the two pictures differ a little in size
        c = cx if sg == 1 else (e[0] + e[1]) / 2 + ((front[0] + front[1]) / 2 - cx) * k; f = foot if sg == 1 else e[3] - (front[3] - foot) * k
        ids = who(items, names, yaw, w, h, k / S.K, c, f); trust = np.zeros((h, w), np.int8)
        for bx in doubt.get(view, ()):
            trust[bx[1]:bx[3], bx[0]:bx[2]] = 1
        im = Image.new("L", (w, h))
        for poly in blank.get(view, ()):
            ImageDraw.Draw(im).polygon([tuple(p) for p in poly], fill=1)
        trust[np.asarray(im) > 0] = 2
        for gi, g in enumerate(names):
            if g.split(".")[0] in skip or g.split(".")[0] in hide.get(view, ()) or (ids == gi + 1).sum() < 60:
                continue
            ys, xs = np.nonzero(ids == gi + 1); x0, x1, y0, y1 = max(xs.min() - 6, 0), min(xs.max() + 7, w), max(ys.min() - 6, 0), min(ys.max() + 7, h)
            box = np.s_[y0:y1, x0:x1]; rgb = a[box][..., :3].astype(np.float32); own = ndi.binary_erosion((ids[box] == gi + 1) & (a[box][..., 3] > 200), iterations=inset)
            if own.sum() < 60:
                continue
            others = [names[n - 1] for n in np.unique(ids[box][ndi.binary_dilation(own, iterations=near_border)]) if n and n != gi + 1]
            mine = colors(g); alien = np.concatenate([colors(o) for o in others] + [np.asarray(foreign, np.float32).reshape(-1, 3)])
            alien = alien[far(alien, mine) > 40] if len(alien) else alien
            depth = ndi.distance_transform_edt(own); q, share = means(rgb[own & (depth > min(5, depth.max() * .4))], 6); q = q[share > .04]
            if len(alien) and len(q):
                q = q[far(q, mine) < far(q, alien)]
            pal = np.concatenate([mine, q]); d = far(rgb, pal); ok = d < like
            if len(alien):
                ok &= d < far(rgb, alien)
            src = own & (ok | ((depth >= near_border) & (trust[box] == 0))) & (trust[box] < 2)
            src = ndi.binary_opening(ndi.binary_closing(src, iterations=1) & own, iterations=1)                 # no single pixels
            src = ndi.binary_erosion(src, iterations=1) | (src & (ndi.distance_transform_edt(own) >= near_border))   # nor half-mixed ones at a border
            if src.sum() < 40:
                continue
            if sg == 1:
                p = rgb[src]; l = p.sum(1); t = np.median(p[l >= np.quantile(l, .45)], 0); wy = ndi.gaussian_filter1d(src.sum(1).astype(float), 7)
                rows = np.stack([ndi.gaussian_filter1d((rgb[..., i] * src).sum(1), 7) for i in range(3)], 1) / np.maximum(wy, 1e-6)[:, None]
                good = np.flatnonzero(wy > .5); tone[g] = (t, good + y0, np.clip(rows[good] / np.maximum(t, 1), .62, 1.08)) if len(good) else (t, np.array([0]), np.ones((1, 3)))
            fill, sure = rgb * src[..., None], src.astype(np.float32)                                         # gaps: soft mean of what is around them, wider and wider
            for s in (1.5, 4, 10, 25):
                b = ndi.gaussian_filter(sure, s); m_ = ndi.gaussian_filter(fill, (s, s, 0)) / np.maximum(b, 1e-6)[..., None]
                new = (sure < .5) & (b > .04); fill[new] = m_[new]; sure[new] = 1
            near = np.where((sure > .5)[..., None], fill, tone[g][0] if g in tone else fill)
            al = np.clip(ndi.gaussian_filter((src | (own & (trust[box] == 2))).astype(np.float32), 1.6) * 2.2 - .35, 0, 1) * ndi.gaussian_filter(ndi.binary_dilation(own).astype(np.float32), .7)
            size = (int(x1 - x0) * up, int(y1 - y0) * up)
            im = Image.fromarray(np.clip(near, 0, 255).astype(np.uint8)).resize(size, Image.LANCZOS).filter(ImageFilter.UnsharpMask(1.6, 90, 2))
            im.putalpha(Image.fromarray((al * 255).astype(np.uint8)).resize(size, Image.BICUBIC))
            for m in items:
                if group(m["name"]) != g or "under" in m["name"] or "skull" in m["name"] or m["name"].startswith(tuple(bare)):
                    continue
                fo = (.42, .72) if g == "hair" else face_on
                v = np.clip((m["N"][:, 2] * sg - fo[0]) / (fo[1] - fo[0]), 0, 1); v = v * v * (3 - 2 * v)
                F = m["F"][(v[m["F"]] > 0).any(1)]
                if not len(F):
                    continue
                ix, F = np.unique(F.ravel(), return_inverse=True); F = F.reshape(-1, 3); P = m["V"][ix]
                U = np.stack([(sg * P[:, 0] * k / S.K + c - x0) / (x1 - x0), (f - P[:, 1] * k / S.K - y0) / (y1 - y0)], -1)
                layers.append(dict(name=f"{m['name']}_{view}", V=(P + m["N"][ix] * (.0007 if g == "head" else .0003)).astype(np.float32), N=m["N"][ix], F=F, U=U.astype(np.float32),
                                   C=np.c_[np.ones((len(ix), 3)), v[ix]].astype(np.float32), image=im, color=(1, 1, 1), mode="BLEND", single=True))
    for m in items:                                                        # cel colours in the drawing's own tone, so the layer has no visible border
        if group(m["name"]) not in tone or m["C"] is None:
            continue
        t, ty, tr = tone[group(m["name"])]
        flat = m["C"][:, :3] * np.asarray(m["color"])
        if m["image"] is not None:
            flat = flat * np.quantile(np.asarray(m["image"].convert("RGB"), np.float32).reshape(-1, 3), .7, axis=0) / 255
        m["C"] = np.clip(m["C"] * np.clip(t / 255 / np.maximum(np.quantile(flat, .6, axis=0), .02), .6, 1.5), 0, 1).astype(np.float32)
        if group(m["name"]).split(".")[0] in level:
            continue
        y = foot - m["V"][:, 1] / S.K; m["C"][:, :3] *= np.stack([np.interp(y, ty, tr[:, i]) for i in range(3)], 1)     # the drawing's light and dark by height goes round
    S.items += layers
    return tone
