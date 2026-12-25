# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Animal people: heads, paws and feet of clay (smooth unions in Rust, engine.organic) fitted to measured outlines,
eyeballs behind real openings, clumps of fur, and markings redrawn from shapes so they stay sharp.
Everything is given in picture pixels."""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

import engine
import parts as PT
import template_head as TH


def stroke(pts, w0, w1, n=40):
    """Brush stroke with a pointed end -> polygon."""
    p = np.array(pts, float); t = np.linspace(0, 1, len(p)); s = np.linspace(0, 1, n)
    c = np.stack([PT.PchipInterpolator(t, p[:, j])(s) for j in range(2)], 1) if len(p) > 2 else p[0] + (p[1] - p[0]) * s[:, None]
    d = np.gradient(c, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6); m = np.stack([-d[:, 1], d[:, 0]], 1)
    w = (w0 + (w1 - w0) * s) * np.minimum(1, s * 8 + .25) / 2
    return np.concatenate([c + m * w[:, None], (c - m * w[:, None])[::-1]])


def closed(pts, n=12):
    """Smooth closed outline through the points (Catmull-Rom)."""
    p = np.array(pts, float); out = []
    for i in range(len(p)):
        a, b, c, d = (p[(i + k) % len(p)] for k in (-1, 0, 1, 2))
        for t in np.arange(n) / n:
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


def drawing(shapes, box, cx, base, px=8):
    """shapes in order: {kind: stroke|closed|ellipse|poly, color, ..., mirror} -> picture of box"""
    x0, y0, x1, y1 = box; ss = 2; k = px * ss
    im = Image.new("RGB", (int((x1 - x0) * k), int((y1 - y0) * k)), tuple(base)); g = ImageDraw.Draw(im)
    for s in shapes:
        kind = s["kind"]
        if kind == "stroke": p = stroke(s["pts"], *s["w"])
        elif kind == "closed": p = closed(s["pts"])
        elif kind == "ellipse":
            a = np.linspace(0, 2 * np.pi, 60); r = np.radians(s.get("tilt", 0)); e = np.stack([np.cos(a) * s["r"][0], np.sin(a) * s["r"][1]], 1)
            p = e @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]]) + s["at"]
        else: p = np.array(s["pts"], float)
        for m in ((0, 1) if s.get("mirror") else (0,)):
            q = p.copy()
            if m: q[:, 0] = 2 * cx - q[:, 0]
            g.polygon([tuple(v) for v in (q - [x0, y0]) * k], fill=tuple(s["color"]))
    return im.resize((im.width // ss, im.height // ss), Image.LANCZOS)


def ear(a, b, tip, depth, nv=30, nu=40):
    """Hollow cone on the base line a-b. -> outside points, inside points (both (nv, nu, 3), closed in u)"""
    a, b, tip = (np.array(p, float) for p in (a, b, tip)); c = (a + b) / 2; e = (b - a) / 2; up = tip - c
    n = np.cross(e, up); n /= np.linalg.norm(n); n = n if n[2] > 0 else -n
    t = np.linspace(-.25, 1, nv)[:, None]; u = np.arange(nu)[None] * 2 * np.pi / nu; q = np.clip(t, 0, 1)
    w = np.where(t < 0, 1.0, (1 - q) ** .75 * (1 + .25 * q))

    def ring(s, front, lift):
        x, y = np.cos(u) * s, np.sin(u) * s
        z = np.where(y > 0, front * y, y)                              # the front side is pushed in: a hollow
        return c + e * (x * w)[..., None] + up * (t * (1 if s == 1 else .93))[..., None] + n * (z * depth * w + lift * w)[..., None]
    return ring(1, -.45, 0), ring(.80, -.25, depth * .10)


def frame(q):
    """Axes of a ball from its degrees: yaw (round the vertical), pitch (nose down), tilt (in the picture)."""
    a, b, c = np.radians([q.get("yaw", 0), q.get("pitch", 0), q.get("tilt", 0)])
    Y = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    X = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    Z = np.array([[np.cos(c), np.sin(c), 0], [-np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Z @ X @ Y


def clay(prims, cx, step=1.0, faces=20000, smooth=4):
    """[{ball: centre, r} | {cone: [a, b], r: [ra, rb]}, k, cut, mirror] -> vertices, faces (Rust side of Sculta)."""
    out = []
    for q in prims:
        for m in ((1, -1) if q.get("mirror") else (1,)):
            flip = lambda p: [cx + (p[0] - cx) * m, p[1], p[2]]
            k, cut = q.get("k", 4), q.get("cut", False)
            if "ball" in q:
                out.append(engine.ball(flip(q["ball"]), q["r"], k, cut, frame(q) @ np.diag([m, 1, 1]) if "axes" not in q else q["axes"]))
            else:
                out.append(engine.cone(flip(q["cone"][0]), flip(q["cone"][1]), *q["r"], k, cut))
    m = engine.organic(out, step, smooth, faces)
    return m.verts.astype(float), m.faces[:, ::-1].astype(np.int64)      # pictures count y downwards: turn the faces


def vertex_normals(V, F):
    n = np.zeros_like(V); k = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    [np.add.at(n, F[:, i], k) for i in range(3)]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


VIEW = {"front": (0, 1, 2, 1), "back": (0, 1, 2, -1), "side": (2, 1, 0, 1), "left": (2, 1, 0, -1), "up": (0, 2, 1, -1), "down": (0, 2, 1, 1)}


class Surface:
    """Finds the point of a mesh that a picture position shows. V, N in picture pixels (y down)."""

    def __init__(self, V, N):
        self.V, self.N, self.t = V, N, {}

    def at(self, view, p):
        a, b, c, sg = VIEW[view]
        if view not in self.t:
            i = np.flatnonzero(self.N[:, c] * sg > .15); self.t[view] = (cKDTree(self.V[i][:, [a, b]]), i)
        tree, i = self.t[view]; p = np.atleast_2d(np.asarray(p, float)); d, j = tree.query(p, k=min(12, len(i)))
        z = self.V[i][:, c][j]; best = (z * sg).max(1, keepdims=True); w = 1 / (d + .3) * (z * sg > best - 6)     # the nearest layer only
        w /= w.sum(1, keepdims=True); q = np.zeros((len(p), 3)); q[:, a], q[:, b], q[:, c] = p[:, 0], p[:, 1], (z * w).sum(1)
        n = (self.N[i][j] * w[..., None]).sum(1)
        return q, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    @staticmethod
    def of(S, name):
        m = next(m for m in S.items if m["name"] == name)
        return Surface(m["V"] / [S.K, -S.K, S.K] + S.org, m["N"] * [1, -1, 1])


def fit(V, q, cx):
    """Bring the clay to the measured outline: half width by height (front picture), front and back line (side picture)."""
    V = V.copy(); y = np.linspace(V[:, 1].min(), V[:, 1].max(), 90); h = (y[1] - y[0]) * 1.2; zm = q["mid"]
    near = [np.abs(V[:, 1] - c) < h for c in y]; mid = np.abs(V[:, 0] - cx) < 5
    cur = np.array([[np.abs(V[m, 0] - cx).max(), *(lambda z: (z.max(), z.min()))(V[m & mid, 2] if (m & mid).any() else V[m, 2])] for m in near])
    for j, key in enumerate(("width", "front", "back")):
        want = PT.curve(q[key], y); have = cur[:, j]
        k = want / np.maximum(have, 1) if j == 0 else (want - zm) / np.where(np.abs(have - zm) < 4, np.sign(have - zm + 1e-9) * 4, have - zm)
        k = ndi.gaussian_filter1d(np.clip(k, .75, 1.35), 2.0, mode="nearest"); s = np.interp(V[:, 1], y, k)
        if j == 0: V[:, 0] = cx + (V[:, 0] - cx) * s
        else: m = V[:, 2] > zm if j == 1 else V[:, 2] <= zm; V[m, 2] = zm + (V[m, 2] - zm) * s[m]
    return V


def polygon(s):
    if s["kind"] == "stroke": return stroke(s["pts"], *s["w"])
    if s["kind"] == "closed": return closed(s["pts"])
    if s["kind"] == "ellipse":
        a = np.linspace(0, 2 * np.pi, 60); r = np.radians(s.get("tilt", 0)); e = np.stack([np.cos(a) * s["r"][0], np.sin(a) * s["r"][1]], 1)
        return e @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]]) + s["at"]
    return np.array(s["pts"], float)


def wrapped(V, F, shapes, base, cx, zc, sf, px=6):
    """Markings given on the front or side picture, drawn on a picture that goes once round the head."""
    ang = np.arctan2(V[:, 0] - cx, V[:, 2] - zc) / (2 * np.pi) + .5; y0, y1 = V[:, 1].min() - 2, V[:, 1].max() + 2
    W, H = int(2 * np.pi * 62 * px), int((y1 - y0) * px); im = Image.new("RGBA", (W * 2, H * 2), (*shapes[0]["color"], 0)); g = ImageDraw.Draw(im)
    for s in shapes:
        P, _ = sf.at(s.get("view", "front"), polygon(s))
        for m in ((1, -1) if s.get("mirror") else (1,)):
            u = np.arctan2((P[:, 0] - cx) * m, P[:, 2] - zc) / (2 * np.pi) + .5
            g.polygon([(a * W * 2, (b - y0) * px * 2) for a, b in zip(u, P[:, 1])], fill=(*s["color"], 255))
    im = im.resize((W, H), Image.LANCZOS); U = np.stack([ang, (V[:, 1] - y0) / (y1 - y0)], 1)
    u = U[F]; far = np.ptp(u[..., 0], 1) > .5; low = far[:, None] & (u[..., 0] < .5)                     # faces over the seam at the back
    old = np.unique(F[low]); new = np.full(len(V), -1); new[old] = len(V) + np.arange(len(old)); F = F.copy(); F[low] = new[F[low]]
    return np.concatenate([V, V[old]]), F, np.concatenate([U, U[old] + [1, 0]]), im, old


def tufts(S, name, sf, rows, cx, color, line=.0010):
    """Pointed clumps of fur growing out of a surface. row: view, path (picture positions), n, len, width, dir, mirror.
    Their root takes the surface's own normal, so no seam is seen where they start."""
    nt, nu = 9, 8; t = np.linspace(0, 1, nt)[:, None, None]; a = np.arange(nu) * 2 * np.pi / nu; X, NN, FF, C, LL, n = [], [], [], [], [], 0
    for r in rows:
        rng = np.random.default_rng(r.get("seed", 5)); pth = np.array(r["path"], float); k = r["n"]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pth, axis=0), axis=1))] if len(pth) > 1 else np.zeros(1)
        s = (np.arange(k) + .5) / k * d[-1] + rng.uniform(-.2, .2, k) * d[-1] / k
        p = np.stack([np.interp(s, d, pth[:, j]) for j in range(2)], 1); R, N = sf.at(r["view"], p); D0 = np.array(r["dir"], float); D0 = D0 / np.linalg.norm(D0)
        size = 1 - r.get("fade", .25) * np.abs(np.linspace(-1, 1, k)) ** 2 if k > 1 else np.ones(1)
        for i in range(k):
            L, W = (r[q] * rng.uniform(.82, 1.15) * size[i] for q in ("len", "width")); nn = N[i]
            D = D0 + rng.normal(0, .10, 3); D = D - nn * (min(D @ nn, 0) * .9 if "out" not in r else D @ nn - r["out"]); D /= np.linalg.norm(D); A = np.cross(nn, D); A /= max(np.linalg.norm(A), 1e-6); B = np.cross(D, A); B = B if B @ nn > 0 else -B
            w = W / 2 * (np.clip(1 - t, 0, 1) ** .8 * (.75 + .9 * t)); mid = R[i] - B * W * .22 + D * L * t + B * r.get("lift", .12) * L * np.sin(t * np.pi * .8)
            P = mid + A * w * np.cos(a)[None, :, None] + B * w * .42 * np.sin(a)[None, :, None]
            G = A * np.cos(a)[None, :, None] * .5 + B * np.sin(a)[None, :, None]; M = nn * (1 - .55 * t) + G * .55 * t
            c = np.array(r.get("color", color)) / 255; c = c * (1 - t) + np.array(r.get("tip", r.get("color", color))) / 255 * t; c = np.broadcast_to(c, P.shape)
            f = PT.triangles(P, True)
            for m in ((1, -1) if r.get("mirror") else (1,)):
                Q, H = (P.copy(), M.copy()); Q[..., 0] = cx + (Q[..., 0] - cx) * m; H = np.broadcast_to(H, P.shape) * [m, 1, 1]
                w3 = S.world(Q.reshape(-1, 3)); fn = np.cross(w3[f[:, 1]] - w3[f[:, 0]], w3[f[:, 2]] - w3[f[:, 0]]); o = ((w3[f].mean(1) - w3.mean(0)) * fn).sum()
                X.append(w3); NN.append((H * [1, -1, 1]).reshape(-1, 3)); FF.append((f if o > 0 else f[:, ::-1]) + n); C.append(c.reshape(-1, 3)); n += len(w3)
                LL.append((line * np.clip((np.broadcast_to(t[..., 0], P.shape[:2]) - .25) / .35, 0, 1)).ravel())
    N = np.concatenate(NN); N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    S.add(name, np.concatenate(X), np.concatenate(FF), None, None, (1, 1, 1), tint=np.concatenate(C), N=N, line=np.concatenate(LL), soft=.55)


def solid(S, name, prims, color, cx, step=.8, faces=6000, line=.0010, soft=1.0, floor=None, **k):
    V, F = clay(prims, cx, step, faces, **k)
    if floor is not None: V[:, 1] = np.minimum(V[:, 1], floor)
    S.add(name, S.world(V), F, None, None, np.array(color) / 255, line=line, soft=soft)


def tube(S, name, paths, color, line=0, shade=False):
    """Thin strips: [[x, y, z, r], ...] each."""
    X, FF, n = [], [], 0
    for p in paths:
        P = PT.build(dict(center=0, parts=[dict(name="s", kind="limb", points=p, res=[32, 10], round=[0, 0])]))[0].grids[0][0]; f = PT.triangles(P, True); w = S.world(P.reshape(-1, 3))
        fn = np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]]); f = f if ((w[f].mean(1) - w.mean(0)) * fn).sum() > 0 else f[:, ::-1]; X.append(w); FF.append(f + n); n += len(w)
    S.add(name, np.concatenate(X), np.concatenate(FF), None, None, np.array(color) / 255, line=line, shade=shade)


def head(S, s):
    """clay -> outline fit -> eye openings with separate eyeballs -> markings -> ears, nose, fur, whiskers"""
    cx = s["cx"]; V, F = clay(s["clay"], cx, .8, s.get("faces", 36000)); V = fit(V, s["outline"], cx); N = vertex_normals(V, F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if ((V[F[:, 0]] - V.mean(0)) * fn).sum() < 0: N = -N                   # y points down here: normals by position, not by winding
    sf = Surface(V.copy(), N); e = s["eye"]; o = closed(e["outline"]); x0, y0 = o.min(0) - 6; x1, y1 = o.max(0) + 6; k = 8
    im = Image.new("L", (int((x1 - x0) * k), int((y1 - y0) * k))); ImageDraw.Draw(im).polygon([tuple(v) for v in (o - [x0, y0]) * k], fill=1); a = np.asarray(im) > 0
    sd = (ndi.distance_transform_edt(a) - ndi.distance_transform_edt(~a)) / k; Sd = lambda x, y: ndi.map_coordinates(sd, [(y - y0) * k, (x - x0) * k], order=1, mode="nearest")
    B, _ = sf.at("front", o); c = o.mean(0); A = np.c_[np.ones(len(o)), o - c]; pl = np.linalg.lstsq(A, B[:, 2], rcond=None)[0]; R = np.abs(o - c).max(0)
    ball = lambda x, y: pl[0] + pl[1] * (x - c[0]) + pl[2] * (y - c[1]) - e.get("deep", 2.0) + e.get("bulge", 4.5) * np.clip(1 - ((x - c[0]) / R[0]) ** 2 - ((y - c[1]) / R[1]) ** 2, -.4, 1)
    pic = drawing(e["shapes"], [x0, y0, 2 * cx - x0, y1], cx, e["base"], 12)
    for m in (1, -1):
        x = cx + (V[:, 0] - cx) * m; d = Sd(x, V[:, 1]); ok = (d > 0) & (N[:, 2] > .1) & (V[:, 2] > s["outline"]["mid"]); q = TH.smooth(d / 1.6)
        V[ok, 2] = (V[:, 2] * (1 - q) + np.minimum(V[:, 2], ball(x, V[:, 1]) - 5) * q)[ok]
        gy, gx = np.meshgrid(np.linspace(y0, y1, 40), np.linspace(x0, x1, 48), indexing="ij"); P = np.stack([cx + (gx - cx) * m, gy, ball(gx, gy)], -1)
        f = PT.triangles(P, False); f = f[(Sd(gx, gy).ravel()[f] > -2.2).all(1)]; u = np.stack([(P[..., 0] - x0) / (2 * (cx - x0)), (gy - y0) / (y1 - y0)], -1).reshape(-1, 2)
        w = S.world(P.reshape(-1, 3)); g = np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]]); f = f if g[:, 2].sum() > 0 else f[:, ::-1]
        S.add(f"eye.{'R' if m == 1 else 'L'}", w, f, u.astype(np.float32), pic, (1, 1, 1), shade=False)
    N2 = vertex_normals(V, F); N2 = N2 if (N2 * N).sum() > 0 else -N2
    W2, F2, U, tex, dup = wrapped(V, F, s["shapes"], s["fur"], cx, s["outline"]["mid"], sf); N2 = np.concatenate([N2, N2[dup]]) * [1, -1, 1]; w = S.world(W2)
    tint = np.ones((len(W2), 3)); lid = np.minimum(np.abs(Sd(W2[:, 0], W2[:, 1])), np.abs(Sd(2 * cx - W2[:, 0], W2[:, 1])))
    S.add("head", w, F2, None, None, np.array(s["fur"]) / 255, N=N2, soft=s.get("soft", .8), line=.0011)
    S.add("markings", w + (N2 * .0004).astype(np.float32), F2, U.astype(np.float32), tex, (1, 1, 1), N=N2, shade=False, mode="BLEND")
    lids = []
    for l in e["lids"]:                                                    # [x, y, r]
        p = np.array(l, float); q = sf.at("front", p[:, :2])[0]; q[:, 2] = np.maximum(q[:, 2], ball(p[:, 0], p[:, 1])) + .2
        q = np.c_[q, p[:, 2]]; lids += [q, q * [-1, 1, 1, 1] + [2 * cx, 0, 0, 0]]
    tube(S, "lids", lids, e["ink"])
    solid(S, "nose", s["nose"]["clay"], s["nose"]["color"], cx, .35, 1500, .0006)
    e = s["ears"]; o, i = ear(e["a"], e["b"], e["tip"], e["depth"]); flip = lambda Q: Q * [-1, 1, 1] + [2 * cx, 0, 0]
    for name, grids, col, line in (("ears", [o, flip(o)], e["color"], .0010), ("ear_insides", [i, flip(i)], e["inside"], 0)):
        X, FF, n = [], [], 0
        for Q in grids:
            w = S.world(Q.reshape(-1, 3)); f = PT.triangles(Q, True); fn = np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]])
            X.append(w); FF.append((f if ((w[f].mean(1) - w.mean(0)) * fn).sum() > 0 else f[:, ::-1]) + n); n += len(w)
        S.add(name, np.concatenate(X), np.concatenate(FF), None, None, np.array(col) / 255, line=line)
    tufts(S, "head_fur", sf, s["fur_rows"], cx, s["fur"])
    if s.get("whiskers"):
        t = np.linspace(0, 1, 12)[:, None]; out = []
        for a, b, r, bow in s["whiskers"]:
            q = np.array(a) + (np.array(b, float) - a) * t + np.array(bow) * (t * (1 - t) * 4); q = np.c_[q, np.maximum(r * (1 - t) ** .8, .12)]; out += [q, q * [-1, 1, 1, 1] + [2 * cx, 0, 0, 0]]
        tube(S, "whiskers", out, [120, 104, 104])


def paws(S, s, cx):
    """Hands with four thick fingers, thumb, pads and claws; measured: wrist, tip. Local axes: along, across (thumb +), palm."""
    w, t = np.array(s["wrist"], float), np.array(s["tip"], float); X = (t - w) / np.linalg.norm(t - w); k = np.linalg.norm(t - w) / 88 * s.get("scale", .9)
    Y = np.array([0, 0, 1.0]) - X * X[2]; Y /= np.linalg.norm(Y); Z = np.cross(X, Y); Z = Z if Z[0] < 0 else -Z; M = np.stack([X, Y, Z])
    p = lambda a, b, c: list(w + k * (a * X + b * Y + c * Z)); ball = lambda q, r, kk: {"ball": p(*q), "r": [k * v for v in r], "axes": M.tolist(), "k": kk * k}
    cone = lambda a, b, r, kk: {"cone": [p(*a), p(*b)], "r": [k * v for v in r], "k": kk * k}
    P = [cone((-14, 0, 0), (16, 0, 0), (12.5, 15), 6), ball((32, 0, 0), (23, 25, 12), 9)]; pads = [ball((35, 0, 9.5), (11, 14, 4.5), 2)]; claws = []
    for b, L in ((-20, 68), (-6.8, 77), (6.8, 78), (20, 71)):
        P += [cone((44, b * .92, 0), (59, b * 1.05, -1), (7.2, 7.2), 3), cone((59, b * 1.05, -1), (L, b * 1.14, 3), (7.4, 6.8), 2)]
        pads.append(ball((L + 1, b * 1.14, 8.0), (5.5, 4.6, 2.6), .5)); claws.append(cone((L + 4, b * 1.15, 1), (L + 14, b * 1.18, 6), (2.5, .5), 0))
    P += [cone((20, 18, 3), (37, 32, 6), (8.5, 7.4), 7), cone((37, 32, 6), (49, 35, 8), (7.4, 6.6), 2)]; pads.append(ball((50, 34, 13.5), (5, 4.5, 2.4), .5)); claws.append(cone((53, 36, 7), (62, 38, 11), (2.4, .5), 0))
    for name, prims, col, f in (("paw", P, s["color"], 9000), ("paw_pads", pads, s["pad"], 2500), ("claws", claws, s["claw"], 1500)):
        V0, F0 = clay(prims, cx, .7 if name == "paw" else .4, f)
        for side, m in (("L", 1), ("R", -1)):
            V = V0 * [m, 1, 1] + [cx - m * cx, 0, 0]; F = F0 if m == 1 else F0[:, ::-1]
            S.add(f"{name}.{side}", S.world(V), F, None, None, np.array(col) / 255, line=.0008 if name != "paw_pads" else 0)


def feet(S, s, cx):
    """s: x (middle), ankle [y, z, r], heel z, toe z, floor, wide"""
    x, fl, z0, z1, w = s["x"], s["floor"], s["heel"], s["toe"], s["wide"] / 2; (ay, az, ar) = s["ankle"]
    P = [{"cone": [[x, ay - 30, az], [x + 1, ay + 30, az + 1]], "r": [ar, ar * 1.02], "k": 4}, {"ball": [x + 2, fl - 22, z0 + 24], "r": [w * .68, 23, 24], "k": 22}, {"ball": [x + 2, fl - 13, (z0 + z1) / 2], "r": [w * .72, 14, (z1 - z0) * .36], "k": 14},
         {"cone": [[x + 2, fl - 40, az + 8], [x + 3, fl - 22, z1 - 44]], "r": [ar * 1.02, w * .72], "k": 22}, {"ball": [x + 3, fl - 15, z1 - 38], "r": [w * .98, 17, 30], "k": 10}]
    claws = []
    for q, dz in ((-.78, 9), (-.27, 1), (.27, 0), (.78, 8)):
        c = x + 3 + q * w; P.append({"ball": [c, fl - 13, z1 - 17 - dz], "r": [w * .29, 14, 18], "k": 3}); claws.append({"cone": [[c, fl - 11, z1 - 3 - dz], [c, fl - 4, z1 + 8 - dz]], "r": [2.8, .5], "k": 0})
    for name, prims, col, f in (("foot", P, s["color"], 9000), ("toe_claws", claws, s["claw"], 1200)):
        V0, F = clay(prims, cx, .8 if name == "foot" else .4, f); V0[:, 1] = np.minimum(V0[:, 1], fl)
        for side, m in (("L", 1), ("R", -1)):
            S.add(f"{name}.{side}", S.world(V0 * [m, 1, 1] + [cx - m * cx, 0, 0]), F if m == 1 else F[:, ::-1], None, None, np.array(col) / 255, line=.0010)
