# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Characters built from separate, named parts (prototype).

A character is a JSON list of parts; nothing here guesses what a picture shows. The list is meant to be
written by a program that measures (numbers) and a local vision model that chooses (which parts, which kind).

Units in the list are PICTURE pixels: x to the right and y down as in the front picture, z towards the viewer
(z = x of a side picture that faces right).

kinds   loft   rows [y, x0, x1, z_back, z_front, (z_mid)] -> closed body of rounded cross-sections
        limb   points [x, y, z, r, (r_z)]                 -> round tube along a curve
        sheet  a cloth or hair panel lying on a loft: angle range, top and hem lines, thickness
        locks  several narrow sheets side by side (hair)
        blob   ellipsoid
"""
from __future__ import annotations

import json
import struct

import numpy as np
import scipy.ndimage as ndi
from scipy.interpolate import PchipInterpolator

import engine

TILE = 384


def curve(keys, x):
    """keys [[x, value], ...] -> smooth monotone interpolation, constant outside."""
    k = np.asarray(keys, float)
    if len(k) == 1:
        return np.full(np.shape(x), k[0, 1])
    return PchipInterpolator(k[:, 0], k[:, 1])(np.clip(x, k[0, 0], k[-1, 0]))


class Loft:
    def __init__(self, p):
        r = np.array([list(q) + ([(q[3] + q[4]) / 2] if len(q) == 5 else []) for q in p["rows"]], float)
        self.n = p.get("square", 2.2)
        t = np.r_[0, np.cumsum(np.sqrt((np.diff(r[:, :5], axis=0) ** 2 * [1, .25, .25, .25, .25]).sum(1)))]
        self.t, self.f = t / t[-1], PchipInterpolator(t / t[-1], r)
        self.tt = np.linspace(0, 1, 800)
        self.yy = np.maximum.accumulate(self.f(self.tt)[:, 0])

    def at_y(self, y):
        return np.interp(y, self.yy, self.tt)

    def point(self, u, t, grow=0.0):
        """u in degrees: 0 = front, 90 = picture right, 180 = back."""
        y, x0, x1, zb, zf, zm = np.moveaxis(self.f(t), -1, 0)
        s, c = np.sin(np.radians(u)), np.cos(np.radians(u))
        a = np.maximum((x1 - x0) / 2, 1e-3) + grow
        b = np.maximum(np.where(c > 0, zf - zm, zm - zb), 1e-3) + grow
        a, b = np.maximum(a, .3), np.maximum(b, .3)
        r = ((np.abs(s) / a) ** self.n + (np.abs(c) / b) ** self.n) ** (-1 / self.n)
        return np.stack([(x0 + x1) / 2 + r * s, y, zm + r * c], -1)


def normals(P, wrap):
    du = (np.roll(P, -1, 1) - np.roll(P, 1, 1)) if wrap else np.gradient(P, axis=1)
    n = np.cross(np.gradient(P, axis=0), du)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


class Part:
    """grids: list of (points (nv, nu, 3), wrap in u, colour factor)."""

    def __init__(self, name, spec):
        self.name, self.spec, self.grids = name, spec, []

    def tube(self, P):
        self.grids.append((P, True, 1.0))

    def panel(self, P, thick, rim=3.0):
        """Closed pillow: two skins that meet at the border."""
        N = normals(P, False)
        nv, nu = P.shape[:2]
        e = np.minimum.outer(np.minimum(np.arange(nv), np.arange(nv)[::-1]) * 1.0, np.minimum(np.arange(nu), np.arange(nu)[::-1]) * 1.0)
        e = np.sqrt(np.clip(e / rim, 0, 1))[..., None]
        out = N if (N * (P - P.mean((0, 1)))).sum() >= 0 else -N
        ref = self.spec.get("_axis")
        if ref is not None:
            out = N if (N * (P - ref) * [1, 0, 1]).sum() >= 0 else -N
        self.grids.append((P + out * e * thick / 2, False, 1.0))
        self.grids.append((P - out * e * thick / 2, False, 0.55))


def build(spec):
    parts, lofts = [], {}
    cx = spec["center"]
    for s in spec["parts"]:
        for side in ((1, -1) if s.get("mirror") else (0,)):
            p = Part(s["name"] + {1: ".L", -1: ".R", 0: ""}[side], dict(s))
            k = s["kind"]
            nv, nu = s.get("res", (72, 72))
            if k == "loft":
                L = lofts[s["name"]] = Loft(s)
                if s.get("guide"):
                    continue
                t, u = np.meshgrid(np.linspace(0, 1, nv), np.arange(nu) * 360 / nu, indexing="ij")
                P = L.point(u, t)
                if "pleats" in s:                      # soft saw-tooth, deeper towards the hem
                    q = (u / 360 * s["pleats"]) % 1
                    saw = np.where(q < .8, q / .8, (1 - q) / .2) - .5
                    ax = L.point(u, t, -10) - P
                    P = P - ax / 10 * (saw * s.get("depth", 6) * np.clip(t * 1.3, .15, 1))[..., None]
                for b in s.get("bumps", ()):           # [x, y, radius, height] on the front (nose, toes)
                    w = np.exp(-((P[..., 0] - b[0]) ** 2 + (P[..., 1] - b[1]) ** 2) / b[2] ** 2) * (P[..., 2] > np.mean(P[..., 2]))
                    P[..., 2] += w * b[3]
                if s.get("open"):                      # cloth end: turn the hem and go back up inside
                    th = s["open"]
                    inner = P[::-1].copy()
                    N = normals(P, True)[::-1]
                    c = P.mean(1, keepdims=True)[::-1]
                    N = np.where(((inner - c) * N).sum(-1, keepdims=True) > 0, N, -N)
                    inner = inner - N * th
                    p.grids.append((np.concatenate([P, inner[: nv // 2]]), True, 1.0)); p.split = nv
                else:
                    p.tube(P)
            elif k == "limb":
                q = np.array([list(a) + ([a[3]] if len(a) == 4 else []) for a in s["points"]], float)
                d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]
                v = np.linspace(0, d[-1], nv)
                C = PchipInterpolator(d, q)(v)
                T = np.gradient(C[:, :3], axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
                B = np.array([0, 0, 1.0]) - T * T[:, 2:3]; B /= np.linalg.norm(B, axis=1, keepdims=True)
                A = np.cross(T, B)
                ends = s.get("round", [1, 1])          # rounded ends, in radii
                m = np.ones(nv)
                for e, dist, r in ((ends[0], v, q[0, 3]), (ends[1], d[-1] - v, q[-1, 3])):
                    if e:
                        m *= np.sqrt(np.clip(1 - np.clip(1 - dist / (e * r), 0, 1) ** 2, 0, 1))
                a = np.arange(nu) * 2 * np.pi / nu
                P = C[:, None, :3] + A[:, None] * (np.cos(a)[None] * (C[:, 3] * m)[:, None])[..., None] \
                    + B[:, None] * (np.sin(a)[None] * (C[:, 4] * m)[:, None])[..., None]
                if s.get("open"):
                    inner = C[::-1, None, :3] + (P[::-1] - C[::-1, None, :3]) * (1 - s["open"] / C[::-1, 3])[:, None, None]
                    p.grids.append((np.concatenate([P, inner[: nv // 2]]), True, 1.0)); p.split = nv
                else:
                    p.tube(P)
            elif k == "blob":
                t, u = np.meshgrid(np.linspace(0, np.pi, nv), np.arange(nu) * 2 * np.pi / nu, indexing="ij")
                a = np.stack([np.sin(t) * np.sin(u), -np.cos(t), np.sin(t) * np.cos(u)], -1) * s["size"]
                g = np.radians(s.get("tilt", 0)); c, n = np.cos(g), np.sin(g)
                p.tube(a @ np.array([[c, n, 0], [-n, c, 0], [0, 0, 1]]) + s["at"])
            else:                                       # sheet, locks
                L = lofts[s["on"]]
                n = s.get("count", 1)
                edges = np.linspace(*s["angles"], n + 1)
                rng = np.random.default_rng(s.get("seed", 1))
                for i in range(n):
                    a0, a1 = edges[i], edges[i + 1]
                    lap = s.get("overlap", 0.0) * (a1 - a0)
                    uu = np.linspace(a0 - lap, a1 + lap, nu); mid = (a0 + a1) / 2
                    f = np.linspace(0, 1, nv)[:, None]
                    drop = rng.uniform(-1, 1) * s.get("jitter", 0)
                    top = L.at_y(curve(s["top"], uu)); hem_y = curve(s["hem"], uu) + drop
                    if n > 1:                           # a lock's end is a soft point, not a cut
                        hem_y = hem_y - s.get("point", 0) * np.abs((uu - mid) / (a1 - a0) * 2) ** 2
                    t = top + (L.at_y(hem_y) - top) * f
                    w = 1 - (1 - curve(s.get("taper", [[0, 1]]), f)) if "taper" in s else np.ones_like(f)
                    u = mid + (uu - mid) * w if n > 1 or "taper" in s else np.broadcast_to(uu, (nv, nu))
                    u = u + s.get("lean", 0) * np.clip(f * 1.6 - .6, 0, 1) ** 1.5   # the tip drifts round the head
                    lift = s.get("lift", 0) + (i % 2) * s.get("stagger", 0)
                    P = L.point(np.broadcast_to(u, (nv, nu)), np.broadcast_to(t, (nv, nu)), lift)
                    c = L.f(t)
                    if "bulge" in s:                    # [angle, y, width angle, height, amount]
                        ba, by, bw, bh, am = s["bulge"]
                        g = np.exp(-((u - ba) / bw) ** 2 - ((P[..., 1] - by) / bh) ** 2) * am
                        d = P - np.stack([(c[..., 1] + c[..., 2]) / 2, c[..., 0], c[..., 5]], -1)
                        P = P + d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6) * g[..., None]
                    x = np.linspace(-1, 1, nu)[None]    # each lock is a little rounded
                    if "round" in s:
                        o = P - np.stack([(c[..., 1] + c[..., 2]) / 2, P[..., 1], c[..., 5]], -1)
                        P = P + o / np.maximum(np.linalg.norm(o, axis=-1, keepdims=True), 1e-6) * ((1 - x ** 2) * s["round"] * np.clip(f * 4, 0, 1))[..., None]
                    p.spec["_axis"] = np.array([cx, 0, c[..., 5].mean()])
                    p.panel(P, s.get("thick", 4))
            if side == -1:
                p.grids = [(g * [-1, 1, 1] + [2 * cx, 0, 0], w, f) for g, w, f in p.grids]
            parts.append(p)
    return parts


def triangles(P, wrap):
    nv, nu = P.shape[:2]
    a = np.arange(nv * nu).reshape(nv, nu)
    j = np.arange(nu if wrap else nu - 1); k = (j + 1) % nu
    A, B, C, D = a[:-1][:, j], a[:-1][:, k], a[1:][:, k], a[1:][:, j]
    F = np.concatenate([np.stack([A, D, C], -1).reshape(-1, 3), np.stack([A, C, B], -1).reshape(-1, 3)])
    if wrap:                                            # flat fans close the ends
        for r, flip in ((a[0], 0), (a[-1], 1)):
            m = np.stack([np.full(nu - 2, r[0]), r[1:-1], r[2:]], -1)
            F = np.concatenate([F, m[:, ::-1] if flip else m])
    return F


def mesh(parts, spec):
    """-> per grid: verts (metres, y up), normals, faces, plus (part, colour factor, split)."""
    k = spec["height"] / (spec["foot"] - spec["head"])
    org = np.array([spec["center"], spec["foot"], spec["depth0"]], float)
    out = []
    for i, p in enumerate(parts):
        for P, wrap, f in p.grids:
            V = (P - org) * [k, -k, k]
            F = triangles(P, wrap)
            N = normals(V, wrap)
            pair = len(p.grids) > 1
            flat = V.reshape(-1, 3)
            fn = np.cross(flat[F[:, 1]] - flat[F[:, 0]], flat[F[:, 2]] - flat[F[:, 0]])
            if pair or not wrap:                        # a skin: away from its twin
                q = next(g for g, _, h in p.grids[(len(out_of(out, i)) // 2) * 2:][:2] if h != f)
                d = V - (q - org) * [k, -k, k]
                sgn = np.sign((N * d).sum()) or 1.0
            else:
                sgn = np.sign((flat[F[:, 0]] * fn).sum()) or 1.0
                t = (N.reshape(-1, 3)[F[:, 0]] * fn).sum()
                N = N * (np.sign(t) or 1.0) * sgn
                sgn = 0
            if sgn:
                N = N * sgn
            if (N.reshape(-1, 3)[F[:, 0]] * fn).sum() < 0:
                F = F[:, ::-1]
            out.append(dict(part=i, P=P, V=V, N=N, F=F, wrap=wrap, f=f, split=getattr(p, "split", None)))
    return out


def out_of(out, i):
    return [o for o in out if o["part"] == i]


def assemble(grids, tile_uv=True):
    """One vertex/normal/face/uv set for the renderer; every grid has its own square of the texture."""
    n = int(np.ceil(np.sqrt(len(grids))))
    V, N, F, U, base = [], [], [], [], 0
    for i, g in enumerate(grids):
        nv, nu = g["V"].shape[:2]
        v, u = np.meshgrid(np.linspace(0, 1, nv), np.linspace(0, 1, nu + 1 if g["wrap"] else nu), indexing="ij")
        W = np.concatenate([g["V"], g["V"][:, :1]], 1) if g["wrap"] else g["V"]
        M = np.concatenate([g["N"], g["N"][:, :1]], 1) if g["wrap"] else g["N"]
        a = np.arange(W.shape[0] * W.shape[1]).reshape(W.shape[:2])
        nn = nu + 1 if g["wrap"] else nu
        r, c = g["F"] // nu, g["F"] % nu
        if g["wrap"]:                                   # faces over the seam use the doubled column
            seam = (c.max(1) - c.min(1) == nu - 1) & (np.ptp(r, 1) > 0)
            c = np.where(seam[:, None] & (c == 0), nu, c)
        f = r * nn + c
        uv = np.stack([u, v], -1).reshape(-1, 2)
        pad = 3 / TILE
        uv = (np.array([i % n, i // n]) + pad + uv * (1 - 2 * pad)) / n
        V.append(W.reshape(-1, 3)); N.append(M.reshape(-1, 3)); F.append(f + base); U.append(uv)
        g["uv"], g["f"], g["vn"] = uv, g["f"], (W.reshape(-1, 3), M.reshape(-1, 3), f)
        base += a.size
    return np.concatenate(V), np.concatenate(N), np.concatenate(F), np.concatenate(U), n


def model(V, N, F, U, tex):
    return engine.from_mesh(V, N, F, U[F], tex)


def _spread(rgb, w, src):
    """Fill what is unknown (w = 0) with the nearest colour of src."""
    j = ndi.distance_transform_edt(~src, return_distances=False, return_indices=True)
    near = rgb[j[0], j[1]]
    soft = np.stack([ndi.gaussian_filter(near[..., i], 2.5) for i in range(3)], -1)
    return np.where(w[..., None] > 0, rgb, soft)


def paint(spec, parts, grids, pics):
    """Texture of every part from the pictures. A pixel is used only for the part that is in front there,
    which is known from the geometry, so nothing is printed through onto the part behind."""
    V, N, F, U, n = assemble(grids)
    size = n * TILE
    ids = np.zeros((size, size, 3), np.uint8)
    for i, g in enumerate(grids):
        ids[(i // n) * TILE:(i // n + 1) * TILE, (i % n) * TILE:(i % n + 1) * TILE] = (g["part"] + 1) % 256
    k = spec["height"] / (spec["foot"] - spec["head"])
    m = model(V, N, F, U, ids)
    looks = {}
    for view, yaw in (("front", 0), ("back", 180), ("side", spec.get("side_yaw", 90))):
        if view not in pics:
            continue
        pic = pics[view].astype(np.float32); h, w = pic.shape[:2]
        c = {"front": spec["center"], "back": spec["center_back"], "side": spec["depth0"]}[view]
        foot = spec["foot"] - spec.get("shift", {}).get(view, 0)
        who = m.render(yaw, w, h, 1 / k, c, foot, textured=True, shade=0)
        looks[view] = (pic, who[..., 0] * (who[..., 3] > 0), foot)
    # the renderer blends nothing at shade 0, but check rather than trust
    tex = np.zeros((size, size, 3), np.float32)
    cache = {}
    for i, g in enumerate(grids):
        p = parts[g["part"]]; s = p.spec
        nv, nu = g["P"].shape[:2]
        q = np.clip((np.arange(TILE) - 3 + .5) / (TILE - 6), 0, 1)
        vv, uu = np.meshgrid(q * (nv - 1), q * (nu if g["wrap"] else nu - 1), indexing="ij")
        up = lambda a: np.stack([ndi.map_coordinates(np.concatenate([a, a[:, :1]], 1) if g["wrap"] else a, [vv, uu], order=1, mode="nearest") if a.ndim == 2 else None], -1)[..., 0]
        P = np.stack([up(g["P"][..., j]) for j in range(3)], -1)
        M = np.stack([up(g["N"][..., j]) for j in range(3)], -1)
        M /= np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-6)
        base = np.array(s.get("color", [128, 128, 128]), np.float32)
        col, tot = np.zeros(P.shape, np.float32), np.zeros(P.shape[:2], np.float32)
        for view in s.get("paint", ["front", "back"]):
            if view not in looks:
                continue
            pic, who, foot = looks[view]
            key = (g["part"], view)
            if key not in cache:
                own = who == g["part"] + 1
                w = ndi.binary_erosion(own & (pic[..., 3] > 200), iterations=s.get("trim", 3))
                like = ndi.uniform_filter(np.abs(pic[..., :3] - base).max(-1), 3) < s.get("near", 45)
                if s.get("strict"):                     # only its own colour, except in the boxes of "keep"
                    ok = like.copy()
                    for x0, y0, x1, y1 in s.get("keep", ()):
                        ok[y0:y1, x0:x1] = True
                    w &= ok
                src = w & like                          # outlines and trimmings are not spread around
                src = src if src.sum() >= 30 else w
                cache[key] = None if src.sum() < 30 else _spread(pic[..., :3], w, src)
            if cache[key] is None:
                continue
            x, y, z = np.moveaxis(P, -1, 0)
            nx, _, nz = np.moveaxis(M, -1, 0)
            dy = y + foot - spec["foot"]
            if view == "front":
                px, face = x, nz
            elif view == "back":
                px, face = spec["center_back"] - (x - spec["center"]), -nz
            else:
                px, face = z, np.abs(nx) - .25          # one side picture serves both sides
            w = np.clip((face - .2) / .35, 0, 1) ** 2
            c = np.stack([ndi.map_coordinates(cache[key][..., j], [dy, px], order=1, mode="nearest") for j in range(3)], -1)
            col += c * w[..., None]; tot += w
        keep = np.clip(tot * 3, 0, 1)[..., None]
        c = col / np.maximum(tot, 1e-6)[..., None] * keep + base * (1 - keep)
        if s.get("flat"):
            c = np.broadcast_to(base, c.shape)
        c = c * g["f"]
        if g["split"]:
            c = np.where((vv > g["split"] - .5)[..., None], base * .45, c)
        tex[(i // n) * TILE:(i // n + 1) * TILE, (i % n) * TILE:(i % n + 1) * TILE] = c
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    return model(V, N, F, U, tex), tex


def glb(parts, grids, tex) -> bytes:
    """Each part is its own named node; all share one texture."""
    import io
    from PIL import Image
    blob, views, acc, meshes, nodes = bytearray(), [], [], [], []

    def add(b, target=None):
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(b), **({"target": target} if target else {})})
        blob.extend(b)
        return len(views) - 1

    def accessor(a, kind, comp, target):
        d = {"bufferView": add(a.tobytes(), target), "componentType": comp, "count": len(a) if a.ndim > 1 else a.size, "type": kind}
        if kind == "VEC3":
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        acc.append(d)
        return len(acc) - 1
    for i, p in enumerate(parts):
        V, N, F, U, b = [], [], [], [], 0
        for g in out_of(grids, i):
            v, n, f = g["vn"]
            V.append(v); N.append(n); F.append(f + b); U.append(g["uv"]); b += len(v)
        a = accessor(np.concatenate(V).astype("<f4"), "VEC3", 5126, 34962)
        nn = accessor(np.concatenate(N).astype("<f4"), "VEC3", 5126, 34962)
        u = accessor(np.concatenate(U).astype("<f4"), "VEC2", 5126, 34962)
        f = accessor(np.concatenate(F).astype("<u4").ravel(), "SCALAR", 5125, 34963)
        meshes.append({"name": p.name, "primitives": [{"attributes": {"POSITION": a, "NORMAL": nn, "TEXCOORD_0": u}, "indices": f, "material": 0}]})
        nodes.append({"name": p.name, "mesh": i})
    buf = io.BytesIO(); Image.fromarray(tex).save(buf, "PNG", compress_level=6)
    im = add(buf.getvalue())
    while len(blob) % 4:
        blob.append(0)
    js = {"asset": {"version": "2.0", "generator": "Character Studio parts"}, "scene": 0,
          "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "accessors": acc, "bufferViews": views,
          "buffers": [{"byteLength": len(blob)}], "images": [{"bufferView": im, "mimeType": "image/png"}],
          "samplers": [{"magFilter": 9729, "minFilter": 9987}], "textures": [{"source": 0, "sampler": 0}],
          "materials": [{"name": "character", "doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": .9}}]}
    j = json.dumps(js).encode(); j += b" " * (-len(j) % 4)
    return struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)) + struct.pack("<II", len(j), 0x4E4F534A) + j \
        + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)


def make(spec, pics):
    parts = build(spec)
    grids = mesh(parts, spec)
    m, tex = paint(spec, parts, grids, pics)
    return m, tex, parts, grids
