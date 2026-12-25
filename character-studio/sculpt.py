# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Any picture -> a smooth, watertight, textured model (character, animal, prop ...).

This file turns images into three 2D maps on the front camera; the Rust engine (engine.py) makes the
solid from them. Nothing here knows what the subject is.

  1. Camera. Every view shows the subject at the same height, so each image gets its own scale.
  2. Front relief. The normal map is integrated into a surface (surface.py). Its large scale comes
     from the monocular depth, fitted to a guess: every part as deep as it is wide (silhouette
     inflation), or the reference body when the picture is in its pose.
  3. The rim. The outline is where front and back meet, so the surface's depth along the outline,
     spread inside as a membrane (Laplace), is the subject's middle sheet. Front relief and back
     relief grow from that sheet to either side and always close. Tilted subjects stay tilted.
  4. Round or flat. On a ball the normals turn away toward the outline, on a box they do not. That
     decides, place by place, between a rounded edge and a wall.
  5. A side view, if there is one, gives the true front and back limit of every row.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

import engine
import figure
from blocks import _fit_depth, inflate
from surface import integrate


@dataclass
class SculptParams:
    detail: int = 448              # voxels along the longest side
    faces: int = 120000            # triangles after Sculta's decimation
    texture: int = 2048
    height_m: float = 1.6          # longest side of the front view
    depth: float = 1.0             # thickness multiplier for what no image shows
    relief: float = 1.0            # strength of the front / back relief
    smooth: float = 0.8            # field smoothing in voxels
    use_body: bool = True          # allow the reference body when the pose matches
    use_side: bool = True
    side_color: bool = True
    face: bool = True              # build drawn faces as faces (figure.py)
    lines: float = 1.0             # depth of the drawn lines


ROUND_ASPECT = 0.85                # depth / width of a rounded part when nothing shows it
FLAT_DEPTH = 1.2                   # wall depth of a flat part, in half-widths
BEND = 0.5                         # how much of the rim's measured bend is believed
BODY_IOU = 0.72                    # a picture this close to the body's outline is in its pose


# ------------------------------------------------------------------ cameras
class Cam:
    """Orthographic camera of one image: metres to pixels, as body.Frame."""

    def __init__(self, yaw, w, h, scale, cx, foot_v):
        self.yaw, self.w, self.h, self.scale, self.cx, self.foot_v = yaw, w, h, scale, cx, foot_v

    def c(self):
        return engine.camera(self.yaw, self.w, self.h, self.scale, self.cx, self.foot_v)

    def rows(self, y):
        return self.foot_v - np.asarray(y) * self.scale - 0.5


def _box(mask):
    r, c = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    if not len(r):
        raise ValueError("The image has no subject.")
    return r[0], r[-1] + 1, c[0], c[-1] + 1


def make_camera(view: dict, yaw: float, height: float) -> Cam:
    """The subject stands on y = 0 and is `height` tall; its box is centred on the axis."""
    m = view["rgba"][..., 3] > 127
    t, b, l, r = _box(m)
    return Cam(yaw, m.shape[1], m.shape[0], (b - t) / height, (l + r) / 2, float(b))


# ------------------------------------------------------------------ maps
def signed_distance(alpha: np.ndarray) -> np.ndarray:
    """Pixels, positive inside; the soft alpha edge places the outline between pixels."""
    a = alpha.astype(np.float32) / 255.0
    m = a > 0.5
    d = np.where(m, ndi.distance_transform_edt(m) - 0.5, 0.5 - ndi.distance_transform_edt(~m))
    near = np.abs(d) < 1.0
    return np.where(near, np.clip(a - 0.5, -0.5, 0.5) * 2 * 0.5 + d * 0.5, d).astype(np.float32)


def _grid_solve(mask, step, pin_w, pin_v, rhs):
    """Laplace-type system on a `step` times coarser grid, bilinear back to full size.
    pin_w, pin_v: (h, w) soft constraint weight and value; rhs: source per cell."""
    H, W = mask.shape
    m = mask
    idx = -np.ones(m.shape, np.int64)
    n = int(m.sum())
    idx[m] = np.arange(n)
    I, J = [], []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        e = m[a] & m[b]
        I.append(idx[a][e]); J.append(idx[b][e])
    I, J = np.concatenate(I), np.concatenate(J)
    A = sp.coo_matrix((-np.ones(2 * len(I)), (np.r_[I, J], np.r_[J, I])), shape=(n, n)).tocsr()
    A = A + sp.diags(-np.asarray(A.sum(1)).ravel() + pin_w[m])
    x = spsolve(A.tocsc(), pin_w[m] * pin_v[m] + rhs[m])
    out = np.zeros(m.shape); out[m] = x
    return out


def _pool(a, step):
    h, w = a.shape[0] // step, a.shape[1] // step
    return a[:h * step, :w * step].reshape(h, step, w, step).sum((1, 3))


def _upsample(a, shape, step):
    gy, gx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return ndi.map_coordinates(a, [(gy + .5) / step - .5, (gx + .5) / step - .5], order=1, mode="nearest")


def membrane(values: np.ndarray, fixed: np.ndarray, mask: np.ndarray, step: int = 4) -> np.ndarray:
    """Smooth sheet inside `mask` through `values` on `fixed` (Laplace equation)."""
    cnt = _pool(fixed.astype(np.float64), step)
    val = _pool(np.where(fixed, values, 0.0), step) / np.maximum(cnt, 1)
    m = (_pool(mask.astype(np.float64), step) > 0) | (cnt > 0)
    out = _grid_solve(m, step, np.where(cnt > 0, 1.0, 1e-6), val, np.zeros(m.shape))
    _, (iy, ix) = ndi.distance_transform_edt(~m, return_indices=True)
    return _upsample(out[iy, ix], mask.shape, step)


def puff(mask: np.ndarray, step: int = 3) -> np.ndarray:
    """Half thickness in pixels of the outline blown up round. Solving laplace(u) = -2 with u = 0 on the
    outline gives u = R^2 - x^2 across a strip, so sqrt(u) is exactly a circle there: limbs become
    tubes, wide parts wide bodies, and where parts meet the thickness changes smoothly (a medial-axis
    inflation jumps there)."""
    m = np.pad(mask, step * 2)
    c = _pool(m.astype(np.float64), step) / step ** 2
    on = c > 0.5
    if not on.any():
        return mask * 1.0
    # missing neighbours are the outline (value 0), half a cell further than a neighbour would be
    k = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    border = ndi.convolve((~on).astype(np.float64), k, mode="constant", cval=1.0)
    u = _grid_solve(on, step, np.maximum(border * 1.5, 1e-9), np.zeros(on.shape), np.full(on.shape, 2.0 * step ** 2))
    u = _upsample(np.maximum(u, 0), m.shape, step)[step * 2:-step * 2, step * 2:-step * 2]
    d = ndi.distance_transform_edt(mask)
    return np.where(mask, np.sqrt(np.maximum(u, 0.5 * d)), 0.0).astype(np.float32)


def _runs(mask, axis):
    """Connected runs along an axis: (label image, centre, half length), per pixel."""
    st = np.zeros((3, 3), int); st[(1, slice(None)) if axis == 1 else (slice(None), 1)] = 1
    lab, n = ndi.label(mask, structure=st)
    pos = np.broadcast_to(np.arange(mask.shape[axis]).reshape((1, -1) if axis == 1 else (-1, 1)), mask.shape)
    cnt = np.bincount(lab.ravel(), minlength=n + 1).astype(np.float64)
    c = np.bincount(lab.ravel(), pos.ravel(), minlength=n + 1) / np.maximum(cnt, 1)
    return lab, pos, c[lab], cnt[lab] / 2


def turning(view: dict, mask: np.ndarray):
    """How round the parts are: 1 as a tube, 0 as a board. Two witnesses, measured per run across the
    part so that the tilt of the whole subject does not count:
      * the normal map: how far the normals turn from one side to the other. Reliable for drawn figures,
        blind on plain objects (it calls an evenly coloured cylinder flat);
      * the depth map: how much the surface falls back toward both ends, against a circle of that width.
        On known models rows of round things gave 0.7 to 1.1, boards and boxes under 0.2; columns are
        less certain, because pictures are deeper at the top.
    The more convinced one counts. Returns (across the narrower direction, along rows)."""
    normal, depth = view["normal"], view.get("depth")
    size = max(np.ptp(np.nonzero(mask.any(1))[0]), np.ptp(np.nonzero(mask.any(0))[0])) + 1
    if depth is not None:
        depth = ndi.gaussian_filter(depth.astype(np.float32), 1.5)
        depth = depth / max(float(depth[mask].max()), 1e-6)
    ks, rs = [], []
    for axis, comp, lo, wide in ((1, normal[..., 0], 0.3, 0.3), (0, -normal[..., 1], 0.7, 0.5)):
        lab, pos, c, r = _runs(mask, axis)
        x = np.where(mask, (pos - c) / np.maximum(r, 1), 0)
        use = mask & (np.abs(x) < 0.93) & (r >= 4)                      # the very edge of the maps is mush
        l, n = lab[use], lab.max() + 1
        tot = lambda a: np.bincount(l, a[use], minlength=n)
        k = tot(x * comp) / np.maximum(tot(x * x), 1e-6)
        if depth is not None:
            q = np.sqrt(1 - np.clip(x, -1, 1) ** 2)
            cnt = np.maximum(np.bincount(l, minlength=n), 1)
            q = q - (tot(q) / cnt)[lab]
            fall = tot(q * depth) / np.maximum(tot(q * q), 1e-6)
            fall = fall / np.maximum(np.bincount(l, r[use], minlength=n) / cnt / size, 0.03)
            k = np.maximum(k, np.clip((fall - lo) / wide, 0, 1))
        ks.append(np.where(mask, k[lab], 0)); rs.append(r)
    w = 1.0 / np.maximum(rs[0], 1) ** 2, 1.0 / np.maximum(rs[1], 1) ** 2
    k = (w[0] * ks[0] + w[1] * ks[1]) / (w[0] + w[1])
    return _masked_blur(k, mask, 0.012 * size), ks[0]


def flatness(turn: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """0 = round, 1 = a face with walls behind its outline. Decided for the subject as a whole: judged
    pixel by pixel, one plate came out half board, half pillow."""
    f = np.clip((0.45 - turn) / 0.25, 0, 1)
    g = float(np.clip((f[mask].mean() - 0.4) / 0.25, 0, 1))
    return np.full(mask.shape, g, np.float32)


def lathe(mask: np.ndarray, turn_rows: np.ndarray, depth: np.ndarray | None = None):
    """A turned object (vase, pawn, cup, bottle, wheel of cheese) shows its own depth: it is as deep as
    it is wide. Finds a vertical axis the rows are symmetric about and checks that the normals turn like
    a cylinder's. The depth map must also fall off as a circle in nearly every row: shoulders, sleeves and
    a face do not (R^2 of 0.75 to 0.89 on figures, over 0.98 on turned objects).
    -> (confidence 0..1, half depth in pixels); parts off the axis (a handle) get none."""
    lab, pos, c, r = _runs(mask, 1)
    zero = np.zeros(mask.shape, np.float32)
    area = mask.sum()
    ax = float(np.median(c[mask]))
    on = mask & (np.abs(c - ax) <= r)                                   # runs that cross the axis
    if on.sum() < 0.6 * area:
        return 0.0, zero
    rad = np.zeros(mask.shape[0])
    rows = np.nonzero(on.any(1))[0]
    for v in rows:
        u = np.nonzero(on[v])[0]
        rad[v] = max(min(ax - u[0], u[-1] + 1 - ax), 0)
    x = np.abs(pos + 0.5 - ax)
    core = on & (x < rad[:, None])
    sym = core.sum() / area
    turn = float(np.average(turn_rows[core])) if core.any() else 0.0
    conf = np.clip((sym - 0.72) / 0.13, 0, 1) * np.clip((turn - 0.5) / 0.2, 0, 1)
    if depth is not None and conf > 0:
        d = ndi.gaussian_filter(depth.astype(np.float32), 1.5)
        fit = []
        for v in rows[::4]:
            u = np.nonzero(core[v] & (x[v] < 0.93 * rad[v]))[0]
            if len(u) < 16:
                continue
            q = (u + 0.5 - ax) / rad[v]
            A = np.stack([np.sqrt(1 - q ** 2), q, np.ones(len(u))], 1)
            lean = d[v, u] - A[:, 1:] @ np.linalg.lstsq(A[:, 1:], d[v, u], rcond=None)[0]
            rest = d[v, u] - A @ np.linalg.lstsq(A, d[v, u], rcond=None)[0]
            fit.append(1 - rest.var() / max(lean.var(), 1e-9))
        conf *= np.clip((np.quantile(fit, 0.4) - 0.93) / 0.04, 0, 1) if fit else 0
    conf = np.clip((conf - 0.5) / 0.3, 0, 1)                            # half a lathe is neither shape
    return float(conf), np.where(core, np.sqrt(np.maximum(rad[:, None] ** 2 - x ** 2, 0)), 0).astype(np.float32)


def relief(view: dict, cam: Cam, target: np.ndarray | None, p: SculptParams):
    """-> (height over the rim sheet >= 0, rim sheet, flatness, guess half thickness, lathe confidence,
    note), metres toward this view's camera, on its pixels."""
    mask = view["rgba"][..., 3] > 127
    mpp = 1.0 / cam.scale
    guess = puff(mask) * mpp * ROUND_ASPECT * p.depth
    d = ndi.distance_transform_edt(mask)
    if view.get("normal") is None:
        return guess, np.zeros_like(guess), np.zeros_like(guess), guess, 0.0, "silhouette only"
    flat, turned = np.zeros(mask.shape, np.float32), 0.0
    if target is None:                                                  # a reference body means a figure
        turn, rows = turning(view, mask)
        turned, deep = lathe(mask, rows, view.get("depth"))
        flat = flatness(turn, mask) * (1 - turned)
        guess = guess * (1 - turned) + turned * np.maximum(guess, deep * mpp * p.depth)
    tgt = np.where(mask, guess, np.nan) if target is None else target
    seen = mask & np.isfinite(tgt)
    prior, note = None, "silhouette guess"
    if view.get("depth") is not None:
        dd = ndi.gaussian_filter(view["depth"].astype(np.float32), 2.0)
        sol = _fit_depth(dd, np.where(seen, tgt, 0), seen)
        if sol is not None and sol[0] > 0:
            prior, note = sol[0] * dd + sol[1], "depth map"
    if prior is None:
        _, (jy, jx) = ndi.distance_transform_edt(~seen, return_indices=True)
        prior = tgt[jy, jx]
        # what faces us all over is flat: no bulge
        prior = prior * (1 - flat) + flat * float(np.median(prior[mask]))
    size = float(np.ptp(np.nonzero(mask.any(1))[0]) + 1) * mpp
    z = integrate(view["normal"], mask, prior, mpp, jump=0.0125 * size)
    z = np.where(mask, z, 0.0)
    rim = mask & (d >= 2) & (d <= 6)
    if not rim.any():
        rim = mask
    sheet = membrane(z, rim, mask)
    h = np.where(mask, z - sheet, 0.0)
    return h, sheet, flat, guess, turned, note


def settle(h, flat, guess, turned, mask, p: SculptParams):
    """Keep the large scale of a relief near the guessed roundness (drawn light and shadow, patterns and
    tights bend the normals over long distances) and all of its finer shape."""
    size = np.ptp(np.nonzero(mask.any(1))[0]) + 1
    sig = 0.02 * size
    lo_h, lo_g = _masked_blur(h, mask, sig), np.maximum(_masked_blur(guess, mask, sig), 1e-5)
    k = np.clip(lo_h / lo_g, 0.65, 1.6) * (1 - turned) + turned
    rnd = guess * k + (h - lo_h) * p.relief * np.clip(guess / lo_g, 0, 1)
    out = (1 - flat) * np.maximum(rnd, 0.3 * guess) + flat * np.maximum(h * p.relief, 0)
    return np.where(mask, out, 0.0)


def steady(sheet, mask, px_per_m, bend=1.0):
    """The rim's depth is only known through the depth map, whose large scale leans and bends. Keep the
    overall tilt (a subject seen from above) and half of what is left."""
    yy, xx = np.nonzero(mask)
    A = np.stack([xx, yy, np.ones(len(xx))], 1).astype(np.float64)
    z = sheet[mask]
    c = np.linalg.lstsq(A, z, rcond=None)[0]
    gy, gx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    plane = c[0] * gx + c[1] * gy + c[2]
    lean = np.hypot(c[0], c[1]) * px_per_m                              # slope, metres per metre
    k = float(np.clip((lean - 0.2) / 0.3, 0, 1))                        # depth maps lean a little by themselves
    return plane * k + (1 - k) * float(z.mean()) + (sheet - plane) * BEND * bend


def _masked_blur(a, mask, sigma):
    if sigma < 0.3:
        return a
    w = ndi.gaussian_filter(mask.astype(np.float32), sigma)
    return np.where(mask, ndi.gaussian_filter(np.where(mask, a, 0).astype(np.float32), sigma) / np.maximum(w, 1e-4), a)


def side_limits(view: dict, cam: Cam, ys: np.ndarray):
    """Front and back limit (world z) of the side silhouette at each height; NaN where empty.
    The side camera is at yaw -90: image right = +z."""
    m = view["rgba"][..., 3] > 127
    # A tail, a ribbon or a strand sticking out says nothing about how thick the body is: only what is
    # as thick as a limb counts, and in every row the run that carries on from the rows around it.
    size = np.ptp(np.nonzero(m.any(1))[0]) + 1
    k = max(1, int(0.013 * size))
    disc = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= k
    solid = ndi.binary_opening(np.pad(m, k), disc)[k:-k, k:-k]
    lab, _, c, half = _runs(solid, 1)
    keep = np.zeros_like(m)
    rows = np.nonzero(solid.any(1))[0]
    if len(rows):
        x = float(np.median(np.nonzero(solid)[1]))
        for v in rows:
            ids, at = np.unique(lab[v][solid[v]], return_index=True)
            u = np.nonzero(solid[v])[0][at]
            best = ids[np.argmax(half[v, u] - 0.6 * np.abs(c[v, u] - x))]
            keep[v] = lab[v] == best
    m = keep if keep.any() else m
    any_ = m.any(1)
    first = np.where(any_, m.argmax(1), np.nan)
    last = np.where(any_, m.shape[1] - m[:, ::-1].argmax(1), np.nan)
    v = cam.rows(ys)
    vi = np.clip(np.round(v).astype(int), 0, len(any_) - 1)
    return (last[vi] - cam.cx) / cam.scale, (first[vi] - cam.cx) / cam.scale


# ------------------------------------------------------------------ side view handling
def mirrored(view: dict) -> dict:
    out = {"rgba": view["rgba"][:, ::-1].copy(), "depth": None, "normal": None}
    if view.get("depth") is not None:
        out["depth"] = view["depth"][:, ::-1].copy()
    if view.get("normal") is not None:
        out["normal"] = view["normal"][:, ::-1] * np.array([-1, 1, 1], np.float32)
    return out


def side_faces_right(front_h: np.ndarray, front_mask: np.ndarray, side: dict) -> bool:
    """Which way the side picture faces: its front edge should follow the front view's relief."""
    prof = np.where(front_mask, front_h, -np.inf).max(1)
    rows = np.nonzero(front_mask.any(1))[0]
    m = side["rgba"][..., 3] > 127
    t, b, *_ = _box(m)
    q = np.linspace(0.02, 0.98, 200)
    a = np.interp(q, np.linspace(0, 1, len(rows)), prof[rows])
    sm = m[t:b]
    right = sm.shape[1] - sm[:, ::-1].argmax(1)
    left = sm.shape[1] - sm.argmax(1)
    qs = np.linspace(0, 1, b - t)
    hp = lambda x: x - ndi.gaussian_filter1d(x, 40)                     # local bumps, not the overall lean
    a = hp(a)
    r, l = hp(np.interp(q, qs, right)), hp(np.interp(q, qs, left))
    cc = lambda x: float((a * x).sum() / (np.linalg.norm(a) * np.linalg.norm(x) + 1e-9))
    return cc(r) >= cc(l) - 0.05                                        # in doubt: as the studio draws them


# ------------------------------------------------------------------ colours
def _spread_color(rgb, w, sigmas=(2, 6, 18, 50, 140), aniso=1.0):
    """Fill colours outward from where w > 0, small distances first."""
    out, have = np.zeros_like(rgb, np.float32), np.zeros(w.shape, np.float32)
    for s in sigmas:
        den = ndi.gaussian_filter(w, (s / aniso, s))
        num = np.stack([ndi.gaussian_filter(rgb[..., c] * w, (s / aniso, s)) for c in range(3)], -1)
        k = np.clip(den / 0.05, 0, 1) * (1 - have)
        out += k[..., None] * num / np.maximum(den, 1e-6)[..., None]
        have += k
    return np.where(have[..., None] > 1e-3, out / np.maximum(have, 1e-3)[..., None], 190.0)


def color_view(view: dict, cam: Cam, weight: float, tolerance: float = 0.0) -> dict:
    """Colours safe to project: the drawn outline and background fringe at the edge are replaced by
    the colour just inside it."""
    rgba = view["rgba"]
    m = rgba[..., 3] > 127
    d = ndi.distance_transform_edt(m)
    edge = max(2.0, 0.0035 * max(m.shape))
    rgb = rgba[..., :3].astype(np.float32)
    good = d > edge
    if good.sum() < 0.3 * m.sum():
        good = m
    _, (iy, ix) = ndi.distance_transform_edt(~good, return_indices=True)
    filled = rgb[iy, ix]
    # soften across the rows of copied pixels, not inside the picture
    soft = np.stack([ndi.gaussian_filter(filled[..., c], 1.5) for c in range(3)], -1)
    filled = np.where(good[..., None], rgb, soft)
    low = np.stack([ndi.gaussian_filter(filled[..., c], 0.005 * max(m.shape)) for c in range(3)], -1)
    return {"cam": cam.c(), "weight": weight, "tolerance": tolerance, "rgb": filled, "low": low,
            "alpha": ndi.binary_dilation(m, iterations=2).astype(np.float32)}


def imagined_back(view: dict, cam: Cam, head=None) -> dict:
    """No back picture: the back takes the colours found just inside the outline at the same height
    (hair around a face, the cloth around a print), never the face or the print itself. A figure is
    dressed all round and has hair at the back of its head: figure.back_picture."""
    rgba = view["rgba"]
    if head is not None:
        v = color_view(dict(view, rgba=np.dstack([figure.back_picture(rgba, head).astype(np.uint8), rgba[..., 3]])), cam, 0.8)
        back = Cam(180.0, cam.w, cam.h, cam.scale, cam.w - cam.cx, cam.foot_v)
        return dict(v, cam=back.c(), rgb=v["rgb"][:, ::-1], low=v["low"][:, ::-1], alpha=v["alpha"][:, ::-1])
    m = rgba[..., 3] > 127
    d = ndi.distance_transform_edt(m)
    _, _, (iy, ix) = inflate(m)
    R = np.maximum(d[iy, ix], 1e-6)
    edge = max(2.0, 0.0035 * max(m.shape))
    band = m & (d > edge) & (d < np.maximum(edge + 3, 0.22 * R))
    if not band.any():
        band = m
    rgb = _spread_color(rgba[..., :3].astype(np.float32), band.astype(np.float32), aniso=4.0)
    rgb = rgb[:, ::-1]
    back = Cam(180.0, cam.w, cam.h, cam.scale, cam.w - cam.cx, cam.foot_v)
    return {"cam": back.c(), "weight": 0.8, "tolerance": 0.0, "rgb": rgb, "low": rgb,
            "alpha": ndi.binary_dilation(m[:, ::-1], iterations=2).astype(np.float32)}


# ------------------------------------------------------------------ the whole thing
def body_match(view: dict, body) -> float:
    """IoU of the picture's outline with the reference body's, both fitted to the same box height."""
    m = view["rgba"][..., 3] > 127
    bm = np.isfinite(body.near_depth(0.0))

    def norm(a):
        t, b, *_ = _box(a)
        cols = np.nonzero(a[t + (b - t) // 3:b])[1]
        cx, k = cols.mean(), (b - t) / 256
        gy, gx = np.mgrid[0:256, -128:128]
        return ndi.map_coordinates(a.astype(np.float32), [t + gy * k, cx + gx * k], order=1) > 0.5
    a, b = norm(m), norm(bm)
    return float((a & b).sum() / max((a | b).sum(), 1))


def body_target(view: dict, cam: Cam, body) -> np.ndarray:
    """The body's front depth on this view's pixels (NaN off the body)."""
    from body import Frame
    k = body.H * cam.scale / _height(view, cam)
    return body.near_depth(cam.yaw, Frame(k, cam.cx, cam.foot_v), (cam.w, cam.h)) * _height(view, cam) / body.H


def body_back(view: dict, cam: Cam, body) -> np.ndarray:
    """World z of the body's back surface on the FRONT view's pixels."""
    from body import Frame
    k = body.H * cam.scale / _height(view, cam)
    nd = body.near_depth(180.0, Frame(k, cam.w - cam.cx, cam.foot_v), (cam.w, cam.h))
    return -nd[:, ::-1] * _height(view, cam) / body.H


def _height(view, cam):
    t, b, *_ = _box(view["rgba"][..., 3] > 127)
    return (b - t) / cam.scale


def sculpt(views: dict, p: SculptParams | None = None, body=None, log=lambda m: None):
    """views: {'front': {...}, optional 'side', 'back'}; each {'rgba', 'depth', 'normal'} at any size.
    -> (engine.Model, stats)"""
    p = p or SculptParams()
    if "front" not in views:
        raise ValueError("A front image is required.")
    fv = views["front"]
    fm = fv["rgba"][..., 3] > 127
    t, b, l, r = _box(fm)
    height = p.height_m * (b - t) / max(b - t, r - l)
    cam = make_camera(fv, 0.0, height)
    notes = []

    iou = body_match(fv, body) if (body is not None and p.use_body) else 0.0
    with_body = iou >= BODY_IOU
    h_f, sheet, flat, guess, turned, note = relief(fv, cam, body_target(fv, cam, body) if with_body else None, p)
    notes.append(f"front: {note}")
    raw_front = h_f
    h_f = settle(h_f, flat, guess, turned, fm, p)

    # the back: its own relief if there is a picture, else the guess; both grow from the front's rim sheet
    wall = flat * FLAT_DEPTH * p.depth * float(ndi.distance_transform_edt(fm).max()) / cam.scale
    if "back" in views:
        bv = views["back"]
        bc = make_camera(bv, 180.0, height)
        hb, _, fb, gb, tb, note = relief(bv, bc, body_target(bv, bc, body) if with_body else None, p)
        notes.append(f"back: {note}")
        bm = bv["rgba"][..., 3] > 127
        hb = settle(hb, fb, gb, tb, bm, p)
        # onto the front camera's pixels: the back camera sees x mirrored
        gy, gx = np.mgrid[0:cam.h, 0:cam.w].astype(np.float32)
        x, y = (gx + 0.5 - cam.cx) / cam.scale, (cam.foot_v - gy - 0.5) / cam.scale
        co = back_px = [bc.rows(y), bc.cx - x * bc.scale - 0.5]
        w = ndi.map_coordinates(bm.astype(np.float32), co, order=1)
        flush = np.where(w > 0.5, ndi.map_coordinates(hb.astype(np.float32), co, order=1) / np.maximum(w, 0.5), guess)
        # The two drawings never have quite the same outline. What is carried over is how much thicker
        # than its outline suggests each place is, so the back closes on the front's outline.
        lo = 0.006 * (b - t)
        rate = np.where(bm, _masked_blur(hb, bm, lo) / np.maximum(_masked_blur(gb, bm, lo), 1e-5), 0)
        fine = np.where(bm, hb - _masked_blur(hb, bm, lo), 0)
        sure = ndi.distance_transform_edt(bm) > 0.008 * (b - t)
        sure = sure if sure.any() else bm
        _, (iy, ix) = ndi.distance_transform_edt(~sure, return_indices=True)
        rate = ndi.gaussian_filter(np.clip(rate[iy, ix], 0.3, 2.5), 0.5 * lo)
        rim = np.clip(ndi.distance_transform_edt(fm) / (0.012 * (b - t)), 0, 1)
        h_b = guess * ndi.map_coordinates(rate, co, order=1, mode="nearest") + ndi.map_coordinates(fine, co, order=1) * rim
        h_b = np.maximum(h_b, 0.3 * guess) * (1 - fb.max()) + flush * fb.max()
        h_b = np.minimum(h_b, np.maximum(guess * 2.5, wall))
    else:
        h_b = guess
    sheet = steady(sheet, fm, cam.scale, (1 - turned) * (1 - float(flat[fm].mean())))
    if with_body:
        bf, bb = body_target(fv, cam, body), body_back(fv, cam, body)
        on = fm & np.isfinite(bf) & np.isfinite(bb)
        core = ndi.binary_erosion(on, iterations=3)
        sheet = membrane((bf + bb) / 2, core if core.any() else on, fm)
        # the body under the clothes, without its toes and muscles, and round where the outline is
        soft = lambda a: _masked_blur(np.where(on, np.nan_to_num(a), 0), on, 0.012 * (b - t)) * _edge(fm)
        low = np.arange(cam.h)[:, None] > b - 0.09 * (b - t)            # only feet are much deeper than wide
        cap = np.where(low, np.inf, 1.7 * guess)
        h_f = np.where(on, np.maximum(h_f, np.minimum(soft(bf - sheet), cap)), h_f)
        if "back" not in views:
            h_b = np.where(on, np.maximum(h_b, np.minimum(soft(sheet - bb), cap)), h_b)
    h_b = np.maximum(h_b, wall)
    head = figure.find_head(fv["rgba"]) if p.face and turned < 0.5 and float(flat[fm].mean()) < 0.5 else None
    if head is not None:
        k = cam.scale
        h_f, h_b, sheet = (a / k for a in figure.shape_head(head, fm, puff, h_f * k, h_b * k, sheet * k))
        notes.append("face found")
    sheet = sheet - float(np.median(sheet[fm]))

    # grid
    s = p.height_m / max(48, min(640, p.detail))
    pad = 4
    W = (r - l) / cam.scale
    nx, ny = int(np.ceil(W / s)) + 2 * pad, int(np.ceil(height / s)) + 2 * pad
    xs = (np.arange(nx) - (nx - 1) / 2) * s
    ys = (np.arange(ny) - pad + 0.5) * s
    sig = max(1.0, 0.0022 * p.height_m * cam.scale)
    # squared heights run straight through the outline to negative values outside (see field.rs)
    uf, ub = _square(h_f, fm, sig), _square(h_b, fm, sig)
    if p.lines > 0:
        size = p.height_m * cam.scale
        cut = figure.ink(fv["rgba"], size)
        if head is not None:
            around = head.face | np.roll(head.face, -int(0.22 * head.width), 0)   # brows and lashes too
            around = ndi.binary_dilation(around, iterations=max(3, int(0.08 * head.width)))
            cut = cut * (1 - ndi.gaussian_filter(around.astype(np.float32), 0.05 * head.width))
        uf = _engrave(uf, cut * 0.0028 * p.height_m * p.lines)
        if "back" in views:
            cut = figure.ink(views["back"]["rgba"], b_size(views["back"], p, height))
            cut = np.where(w > 0.5, ndi.map_coordinates(cut, back_px, order=1), 0)
            ub = _engrave(ub, cut * 0.0028 * p.height_m * p.lines)
    _, (iy, ix) = ndi.distance_transform_edt(~fm, return_indices=True)
    sheet = _masked_blur(sheet, fm, sig)[iy, ix]
    X, Y = np.meshgrid(xs, ys)
    co = [cam.rows(Y), cam.cx + X * cam.scale - 0.5]
    grab = lambda a: ndi.map_coordinates(a.astype(np.float32), co, order=1, mode="nearest")
    out = np.pad(fv["rgba"][..., 3], 0)
    sd = ndi.gaussian_filter(signed_distance(out), max(0.5, 0.25 * s * cam.scale)) / cam.scale
    outside = np.maximum(np.maximum(-co[0], co[0] - (cam.h - 1)), np.maximum(-co[1], co[1] - (cam.w - 1)))
    outline = grab(sd) - np.clip(outside, 0, None) / cam.scale
    MID, UF, UB = grab(sheet), grab(uf), grab(ub)

    # the side view
    sils, side_view, side_cam = [], None, None
    if p.use_side and "side" in views:
        side_view = views["side"]
        if not side_faces_right(np.where(fm, raw_front, 0), fm, side_view):
            side_view = mirrored(side_view)
            notes.append("side image faced left: mirrored")
        side_cam = make_camera(side_view, -90.0, height)
        hi, lo = side_limits(side_view, side_cam, ys)
        hw = np.zeros(ny)
        if head is not None:                                            # one scale for the whole head
            hw = np.clip((head.chin + 0.12 * head.width - cam.rows(ys)) / (0.12 * head.width), 0, 1)
        MID, UF, UB, ok, off = _fit_side(MID, UF, UB, outline > 0, hi, lo, ys, s, hw)
        if ok:
            side_cam.cx -= off * side_cam.scale                          # world z = side z + off
            sm = signed_distance(side_view["rgba"][..., 3])
            sm = ndi.gaussian_filter(sm, max(0.5, 0.3 * s * side_cam.scale))
            sm = (sm + 0.75 * s * side_cam.scale) / side_cam.scale
            if head is not None:                                        # its shape is known better than its profile
                row = np.interp((side_cam.foot_v - np.arange(side_cam.h) - 0.5) / side_cam.scale, ys, hw)
                sm = sm + (row * 0.05 * head.width / cam.scale)[:, None]
            sils.append((side_cam.c(), sm))
        else:
            side_view = None
            notes.append("side image does not fit the front view: ignored")

    ins = outline > 0
    UF = _blunt(UF, ins, s)
    ZF, ZB = MID + np.sqrt(np.maximum(UF, 0)), MID - np.sqrt(np.maximum(UB, 0))
    z0, z1 = float(ZB[ins].min()) - pad * s, float(ZF[ins].max()) + pad * s
    nz = int(np.ceil((z1 - z0) / s))
    if nz * nx * ny > 260_000_000:
        raise ValueError("The model would be too deep; lower the detail or the depth.")
    log(f"grid {nx}x{ny}x{nz}")
    model = engine.sculpt(outline, MID, UF, UB, s, (xs[0], ys[0], z0), nz, sils, sigma=p.smooth,
                          target_faces=int(np.clip(p.faces, 500, 190000)))
    model.camera = cam

    tex = [color_view(fv, cam, 1.0)]
    if head is not None and side_view is not None:                      # ears are the side view's business
        l0, r0 = np.nonzero(fm[head.cheek])[0][[0, -1]]
        l0, r0 = max(l0, head.cx - head.half * 1.2), min(r0, head.cx + head.half * 1.2)
        ear_px = np.abs(np.arange(cam.w) - (l0 + r0) / 2) > 0.72 * (r0 - l0) / 2
        ear = np.zeros((cam.h, cam.w), np.float32)
        ear[head.cheek - int(0.35 * head.width):head.chin, ear_px] = 1
        ear = ndi.gaussian_filter(ear * ndi.binary_dilation(head.skin, iterations=4), 1.5)
        tex[0]["alpha"] = tex[0]["alpha"] * (1 - np.clip(1.5 * ear, 0, 1))
    if "back" in views:
        tex.append(color_view(views["back"], make_camera(views["back"], 180.0, height), 1.0))
        if head is not None and side_view is not None:
            e = ndi.map_coordinates(ear[:, ::-1], [cam.rows((bc.foot_v - np.arange(bc.h)[:, None] - 0.5) / bc.scale) * np.ones(bc.w),
                                    cam.w - 1 - cam.cx + 0.5 + (np.arange(bc.w) + 0.5 - bc.cx) / bc.scale * cam.scale * np.ones((bc.h, 1))], order=1)
            tex[-1]["alpha"] = tex[-1]["alpha"] * (1 - np.clip(1.5 * e, 0, 1))
    else:
        tex.append(imagined_back(fv, cam, head))
    if side_view is not None and p.side_color:
        mir = mirrored(side_view)
        mc = Cam(90.0, side_cam.w, side_cam.h, side_cam.scale, side_cam.w - side_cam.cx, side_cam.foot_v)
        for sv, sc in ((side_view, side_cam), (mir, mc)):
            body_part = color_view(sv, sc, 0.5, tolerance=45.0)
            if head is not None:
                # The head has the same outline in every picture, so its side is taken as drawn. Below it
                # an arm may hang where the model has none: there the colours have to agree.
                y = (sc.foot_v - np.arange(sc.h) - 0.5) / sc.scale
                on_head = np.clip((y - (cam.foot_v - head.chin) / cam.scale) * cam.scale / (0.06 * head.width), 0, 1)[:, None]
                # its front third shows the eye again, a little off the front picture's: not used
                sm2 = sv["rgba"][..., 3] > 127
                hr = sm2[(on_head[:, 0] > 0.99) & sm2.any(1)].any(0)
                x0, x1 = np.nonzero(hr)[0][[0, -1]]
                q = (np.arange(sc.w) - x0) / max(x1 - x0, 1)
                q = q if sc.yaw < 0 else 1 - q
                behind = figure.smooth01((0.66 - q) / 0.12)
                tex.append(dict(body_part, tolerance=0.0, weight=0.8,
                                alpha=(body_part["alpha"] * on_head * behind).astype(np.float32)))
                body_part["alpha"] = (body_part["alpha"] * (1 - on_head)).astype(np.float32)
            tex.append(body_part)
    model.bake(tex, p.texture)

    st = dict(model.info)
    st.update({"method": "sculpt", "views": [v for v in ("front", "side", "back") if v in views],
               "with_body": with_body, "body_iou": round(iou, 3), "flat": round(float(flat[fm].mean()), 2), "turned": round(turned, 2),
               "grid": [nx, ny, nz], "voxel_m": round(s, 5), "notes": notes, "params": asdict(p)})
    return model, st


def _edge(mask):
    """0 at the outline, 1 on the ridge of every part, round in between."""
    d = ndi.distance_transform_edt(mask)
    _, _, (iy, ix) = inflate(mask)
    size = np.ptp(np.nonzero(mask.any(1))[0]) + 1
    q = np.clip(1.15 * d / np.clip(d[iy, ix], 1, 0.022 * size), 0, 1)
    return np.sqrt(1 - (1 - q) ** 2)


def _square(h, mask, sigma):
    """h^2, continued past the outline as an odd reflection, lightly blurred."""
    u = np.where(mask, h, 0).astype(np.float64) ** 2
    _, (iy, ix) = ndi.distance_transform_edt(~mask, return_indices=True)
    gy, gx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    my, mx = np.clip(2 * iy - gy, 0, mask.shape[0] - 1), np.clip(2 * ix - gx, 0, mask.shape[1] - 1)
    rim = u[iy, ix]
    far = np.where(mask[my, mx], u[my, mx], rim)
    return ndi.gaussian_filter(np.where(mask, u, np.minimum(2 * rim - far, rim)), sigma)


def _blunt(u, ins, s):
    """A part much deeper than it is wide (a shoe seen from its tip) is long, not pointed: its sides run
    straight before they round off."""
    lab, _, _, half = _runs(ins, 1)
    top = np.zeros(lab.max() + 1)
    np.maximum.at(top, lab.ravel(), np.where(ins, u, 0).ravel())
    top = top[lab]
    g = np.clip(1.3 * half * s / np.sqrt(np.maximum(top, 1e-9)), 0.3, 1)
    g = _masked_blur(g, ins, 1.5)
    return np.where(ins & (u > 0), np.maximum(top, 1e-9) * np.clip(u / np.maximum(top, 1e-9), 1e-6, 1) ** g, u)


def _engrave(u, depth):
    """Lower the surface sqrt(u) by `depth`, never through the sheet."""
    h = np.sqrt(np.maximum(u, 0))
    return np.where(u > 0, np.maximum(h - np.minimum(depth, 0.3 * h), 0) ** 2, u)


def b_size(view, p, height):
    return p.height_m * make_camera(view, 180.0, height).scale


def _fit_side(MID, UF, UB, ins, hi, lo, ys, s, head):
    """Move and scale every row so its front and back limits are the side view's. `head`: 0..1 per row,
    where one common scale is used: row by row, a nose would pull the whole face forward."""
    n = len(ys)
    HF, HB = np.sqrt(np.maximum(UF, 0)), np.sqrt(np.maximum(UB, 0))
    ZF, ZB = MID + HF, MID - HB
    f = np.where(ins, ZF, -np.inf).max(1)
    b = np.where(ins, ZB, np.inf).min(1)
    ok = np.isfinite(f) & np.isfinite(b) & np.isfinite(hi) & np.isfinite(lo)
    f, b, hi, lo = (np.where(ok, a, 0.0) for a in (f, b, hi, lo))
    ok &= f - b > s
    if ok.sum() < 0.5 * ins.any(1).sum():
        return MID, UF, UB, False, 0.0
    off = float(np.median((f + b)[ok] - (hi + lo)[ok]) / 2)
    hi, lo = hi + off, lo + off
    k = (hi - lo)[ok] / (f - b)[ok]
    if not 0.25 < np.median(k) < 4.0:
        return MID, UF, UB, False, 0.0
    idx = np.nonzero(ok)[0]
    fill = lambda a: ndi.gaussian_filter1d(np.interp(np.arange(n), idx, a[idx]), max(1.0, 0.006 * n))
    f, b, hi, lo = (fill(a) for a in (f, b, hi, lo))
    k = np.clip((hi - lo) / np.maximum(f - b, 1e-6), 0.4, 2.5)
    old, new = (f + b) / 2, (hi + lo) / 2
    hr, reach_b = head > 0.99, np.zeros((n, 1))
    if hr.any() and (hr & ok).sum() > 8:
        r = hr & ok & (f - b > 0.5 * (f - b)[hr].max())                 # the crown says little
        kh, shift = float(np.clip(np.median(k[r]), 0.75, 1.35)), float(np.median((new - old * np.median(k[r]))[r]))
        k = head * kh + (1 - head) * k
        new = head * (old * kh + shift) + (1 - head) * new
        reach = 0.12 * float((hi - lo)[r].max()) * head
        hi, lo, reach_b = hi + reach, lo - reach, reach[:, None]
    f, b, hi, lo, k, old, new, head = (a[:, None] for a in (f, b, hi, lo, k, old, new, head))
    # The limits belong to the row's thickest part. An arm beside the body is in the same rows but says
    # nothing about them (the side picture may hold it elsewhere): it only has to stay inside.
    T = np.where(ins, ZF - ZB, 0)
    w = np.clip((T / np.maximum(T.max(1, keepdims=True), 1e-6) - 0.45) / 0.35, 0, 1)
    w = _masked_blur(w, ins, 0.008 * n)
    w = np.where(ins, w, 0) + np.where(ins, 0, 1) * _near(w, ins)
    w = np.maximum(w, head)
    F, B, C = (w * (new + (Z - old) * k) + (1 - w) * Z for Z in (ZF, ZB, MID))
    c = np.clip(C, lo, hi)
    hf, hb = np.minimum(F - C, np.maximum(hi - c, 0)), np.minimum(C - B, np.maximum(c - lo, 0))
    g = w * k + (1 - w)
    # the nape is drawn in the side view: the back of the head follows it row by row
    m0 = np.where(ins, C, np.inf).min(1, keepdims=True)
    deep = np.where(ins, hb, 0).max(1, keepdims=True)
    fit = np.clip((m0 - (lo + reach_b)) / np.maximum(deep, 1e-6), 0.35, 1.4)
    fit = ndi.gaussian_filter1d(np.where(np.isfinite(fit), fit, 1), 0.008 * n, axis=0)
    hb = hb * (head * fit + 1 - head)
    keep = lambda U, h: np.where(U > 0, np.maximum(h, 0) ** 2, U * g ** 2)
    return c, keep(UF, hf), keep(UB, hb), True, off


def _near(a, mask):
    _, (iy, ix) = ndi.distance_transform_edt(~mask, return_indices=True)
    return a[iy, ix]


def preview(model, angles=(0, -45, -90, -135, 180, 45), px: int = 512, textured=True, shade=0.35):
    """Contact sheet of the model."""
    from PIL import Image
    v = model.verts
    hgt = float(v[:, 1].max())
    rad = float(np.hypot(v[:, 0], v[:, 2]).max())
    scale = min(px * 0.9 / hgt, px * 0.46 / rad)
    foot = px / 2 + hgt * scale / 2
    tiles = []
    for a in angles:
        im = model.render(a, px, px, scale, px / 2, foot, textured=textured, shade=shade)
        bg = np.full((px, px, 3), 52, np.uint8)
        tiles.append(np.where(im[..., 3:] > 0, im[..., :3], bg))
    return Image.fromarray(np.concatenate(tiles, 1))
