# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Head from a well-made template (prototype): the CC0 VRoid sample's face and eyes are bent to the
proportions of a picture, hair is built from many flat layered locks.

Picture pixels as in parts.py (x right, y down, z towards the viewer). Output is a GLB with several
materials (the lashes need alpha), shaded in the vertex colours so that it looks drawn in any viewer.
"""
from __future__ import annotations

import io
import colorsys
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

import parts as PT

VRM = Path(__file__).resolve().parent / "models" / "mannequin" / "Sendagaya_Shino.vrm"


class Vrm:
    def __init__(self, path=VRM):
        b = Path(path).read_bytes()
        n = struct.unpack("<I", b[12:16])[0]
        self.J, self.B = json.loads(b[20:20 + n]), b[28 + n:]

    def acc(self, i):
        a = self.J["accessors"][i]; v = self.J["bufferViews"][a["bufferView"]]
        t = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]]
        c = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        return np.frombuffer(self.B, t, a["count"] * c, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, c)

    def image(self, i):
        v = self.J["bufferViews"][self.J["images"][i]["bufferView"]]; o = v.get("byteOffset", 0)
        return Image.open(io.BytesIO(self.B[o:o + v["byteLength"]])).convert("RGBA")

    def prim(self, mesh, k, morph=None):
        """positions and normals facing +z, uv, faces. morph: {end of a template expression's name: weight}"""
        p = self.J["meshes"][mesh]["primitives"][k]; a = p["attributes"]
        pos = self.acc(a["POSITION"]).copy()
        names = p.get("extras", {}).get("targetNames") or self.J["meshes"][mesh].get("extras", {}).get("targetNames") or []
        for n, w in (morph or {}).items():
            pos += w * self.acc(p["targets"][next(i for i, x in enumerate(names) if x.endswith(n))]["POSITION"])
        ix, F = np.unique(self.acc(p["indices"]).ravel(), return_inverse=True)
        r = np.array([-1, 1, -1], np.float32)
        return dict(V=pos[ix] * r, N=self.acc(a["NORMAL"])[ix] * r, U=self.acc(a["TEXCOORD_0"])[ix].copy(), F=F.reshape(-1, 3))


def finer(m, times=1):
    """Split every triangle in four; new points follow the curve given by the normals (PN triangles)."""
    for _ in range(times):
        F = m["F"]; n = len(m["V"])
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        q, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.ravel() + n; k = len(F)
        a, b, c = inv[:k], inv[k:2 * k], inv[2 * k:]
        A, B = m["V"][q[:, 0]], m["V"][q[:, 1]]; na, nb = m["N"][q[:, 0]], m["N"][q[:, 1]]
        mid = (A + B) / 2 - (((B - A) * na).sum(1, keepdims=True) * na + ((A - B) * nb).sum(1, keepdims=True) * nb) / 8
        nm = na + nb; nm = nm / np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-6)
        m = {**m, "V": np.concatenate([m["V"], mid]), "N": np.concatenate([m["N"], nm]), "U": np.concatenate([m["U"], m["U"][q].mean(1)]),
             "F": np.concatenate([np.stack(t, 1) for t in ((F[:, 0], a, c), (a, F[:, 1], b), (c, b, F[:, 2]), (a, b, c))])}
    return m


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def fit_face(s, face):
    """Template metres -> picture pixels. face: the template's face points; its outline is measured row by row and
    pushed onto the outline measured in the picture (s["jaw"]: [y, half width]) until both agree."""
    t = dict(eye_x=.041, eye_y=1.478, chin=1.383, nose=.108, mouth=1.4225)  # the template's own points
    sx = s["eye_dx"] / t["eye_x"]; sy = (s["chin"] - s["eye_y"]) / (t["eye_y"] - t["chin"]); sz = (sx + sy) / 2
    px = lambda y: s["eye_y"] + (t["eye_y"] - y) * sy
    e = s["eye_y"]                                                         # unchanged at the eyes and from the chin on
    at = [[e - 2, e + 4, px(1.4437), px(t["mouth"] - .013), s["chin"], s["chin"] + 20], [e - 2, e + 4, s["nose_y"], s["mouth_y"], s["chin"], s["chin"] + 20]]
    slide = PT.PchipInterpolator(*at)
    want = np.array(s["jaw"], float); rows = np.arange(want[0, 0] - 14, s["chin"] + .1, 1.0); k = np.ones(len(rows))

    def f(P, lids=True, plain=False):
        x, y, z = np.moveaxis(np.asarray(P, float), -1, 0)
        yp = s["eye_y"] + (t["eye_y"] - y) * sy
        yp = np.where((yp > at[0][0]) & (yp < at[0][-1]), slide(np.clip(yp, at[0][0], at[0][-1])), yp)               # nose and mouth at the picture's heights
        yp = yp + s.get("jaw_drop", 0) * np.exp(-((z - .040) / .026) ** 2) * np.clip((yp - s["eye_y"] - 12) / 22, 0, 1) \
            * smooth(np.abs(x) / .052) * smooth((s["chin"] - yp) / 20)            # corner of the jaw
        low = np.clip((yp - s["eye_y"] - 14) / 12, 0, 1)                   # beside the eyes only the cheek moves
        w = 1 + (0 if plain else np.interp(yp, rows, k) - 1) * np.maximum(low, np.clip((np.abs(x) - .032) / .04, 0, 1))
        gm = np.exp(-(x / .021) ** 4 - ((y - t["mouth"] + .010) / .013) ** 4)     # mouth width
        w = w * (1 + (s.get("mouth", 1) - 1) * gm)
        if lids:
            a = np.abs(x) - t["eye_x"]; v = y - t["eye_y"]
            g = np.exp(-(a / .036) ** 4 - (v / .030) ** 4)
            o = np.where(v > 0, s.get("lid_top", 1), s.get("lid_low", 1))
            yp = s["eye_y"] + (yp - s["eye_y"]) * (1 + (o - 1) * g) - s.get("eye_tilt", 0) * a / .02 * g
            x = x + np.sign(x) * a * (s.get("eye_wide", 1) - 1) * g
        return np.stack([s["cx"] + x * sx * w, yp, s["nose_z"] + (z - t["nose"]) * sz], -1)
    goal = np.interp(rows, want[:, 0], want[:, 1])
    for _ in range(8):
        q = f(face); half = np.array([np.abs(q[np.abs(q[:, 1] - y) < 1.6, 0] - s["cx"]).max(initial=0) for y in rows])
        c = np.where(half > 1, goal / np.maximum(half, 1), 1)
        k = k * np.clip(c, .8, 1.25); i = np.searchsorted(rows, want[0, 0]); k[:i] = k[i]
        k = PT.ndi.gaussian_filter1d(k, 2.2, mode="nearest")
    f.error = np.abs(half - goal)[rows >= want[0, 0]]
    return f


def lock(L, a0, a1, top, hem, lift, thick, tip=1.0, lean=0.0, curl=0.0, nu=9, nv=42, start=.55):
    """One flat strand on the loft L: angles a0..a1, hem (y at a0, y at a1), tip = width left at the end."""
    s = np.linspace(-1, 1, nu)
    f = np.linspace(0, 1, nv)[:, None]
    t0 = L.at_y(top); t1 = L.at_y(np.interp(s, [-1, 1], hem))[None]
    t = t0 + (t1 - t0) * f
    g = np.clip((f - start) / (1 - start), 0, 1)
    u = (a0 + a1) / 2 + s[None] * (a1 - a0) / 2 * (1 - (1 - tip) * g ** 1.4) + lean * g ** 1.3
    body = np.sqrt(np.clip(1 - s ** 2, 0, 1))[None] * np.minimum(1, .25 + 3 * f) * (1 - .55 * g ** 2)
    up = L.point(u, t, lift + thick * body - curl * g ** 2)
    dn = L.point(u, t, lift - .35 * thick * body - curl * g ** 2)
    P = np.concatenate([up, dn[:, -2:0:-1]], 1)
    across = np.r_[(s + 1) / 2, ((s + 1) / 2)[-2:0:-1]]
    return P, np.broadcast_to(across, P.shape[:2])


def hair_texture(base, shine, y0, y1, bands=6, seed=3):
    """Hair as it is painted for animation: flat colour, one hard shadow side, a few ink lines, a jagged ring of light.
    One column per kind of lock; v = height on the head."""
    W, H = 256, 1536; rng = np.random.default_rng(seed); out = []; b = np.asarray(base, float); q = shadow(b / 255)
    y = np.linspace(y0, y1, H)[:, None]; x = np.linspace(-1, 1, W)[None]; hard = lambda d, w: np.clip(d / w + .5, 0, 1)
    for k in range(bands):
        r = rng.uniform(size=8); c = np.ones((H, W, 1)) * b
        e = .52 + .16 * np.sin(y * .035 + r[0] * 6) - .30 * np.clip((y - 150) / 60, 0, 1) * r[1]                # border of the shadow side
        m = hard(x - e, .03); g = -.55 + .5 * r[2]; m = np.maximum(m, hard(.07 * np.clip((y - 118 - 30 * r[3]) / 40, 0, 1) - np.abs(x - g - .03 * np.sin(y * .05)), .02))
        c = c * (1 - m[..., None] + m[..., None] * q)
        for s in (r[4] * 1.2 - .6, r[5] * 1.2 - .6):                                                           # ink lines, thin and pointed
            w = .016 * np.clip((y - 90 - 40 * r[6]) / 60, 0, 1); c = c * (1 - (hard(w - np.abs(x - s), .012) * (w > 0))[..., None] * (1 - q ** 2.2))
        saw = np.abs(((x * (2.5 + k % 3) + r[7] * 3) % 1) - .5) * 2; h = shine["h"] * (.35 + .9 * saw)
        ring = hard(h - np.abs(y - shine["y"] - 3 * np.sin(x * 2 + k)), .5) * hard(.80 - np.abs(x), .04) * (saw > .12)
        c = c + (np.asarray(shine["color"], float) - c) * ring[..., None]; out.append(c)
    return np.clip(np.concatenate(out, 1), 0, 255).astype(np.uint8), bands


def tone(N, side=.0):
    """How much a surface faces the light: from above and the upper left, as bright behind as in front."""
    return N[:, 1] * .5 + np.abs(N[:, 2]) * .55 - N[:, 0] * .3


WHITE = [.80, .79, .88]                                                   # shadow on white things; measure it in the picture
EDGE = .10                                                                # below this a surface is in shadow
LINE = 1.75                                                               # all outlines, relative to the sizes in the lists


def shadow(color):
    """Shadow colour of a flat colour as factors: darker, a little more saturated, turned towards violet."""
    c = np.clip(np.asarray(color, float), .02, 1); h, s, v = colorsys.rgb_to_hsv(*c)
    if s < .12: q = np.array(WHITE) if v > .5 else np.array([.62, .60, .72])
    else:
        t = ((.72 - h + .5) % 1) - .5; q = np.array(colorsys.hsv_to_rgb((h + np.sign(t) * min(abs(t), .035)) % 1, min(1, s * 1.12 + .05), v * .74)) / c
    return np.clip(q, 0, 1)


def ramp(q):
    """Lit | shadow | deep shadow with hard edges; the light value of a vertex is its place on this strip, so the
    border between the tones is found per pixel and stays sharp."""
    d = np.linspace(-.6, 1.2, 512)[:, None]; st = lambda e: np.clip((d - e) / .012 + .5, 0, 1); q = np.asarray(q)
    c = q ** 1.7 + (q - q ** 1.7) * st(EDGE - .36); c = c + (1 - c) * st(EDGE)
    return Image.fromarray((np.clip(np.repeat(c[None], 4, 0), 0, 1) * 255).round().astype(np.uint8))


class Scene:
    def __init__(self, K, org):
        self.K, self.org, self.items, self.ramps = K, np.asarray(org, float), [], {}

    def world(self, P):
        return ((P - self.org) * [self.K, -self.K, self.K]).astype(np.float32)

    def add(self, name, V, F, U=None, image=None, color=(1, 1, 1), shade=True, mode="OPAQUE", line=0.0, N=None, tint=None, line_color=None, soft=1.0, fold=None, under=None):
        """V in metres. Normals are recomputed over welded points, so seams stay smooth."""
        _, w = np.unique(np.round(V, 6), axis=0, return_inverse=True); w = w.ravel()
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        acc = np.zeros((w.max() + 1, 3)); [np.add.at(acc, w[F[:, i]], fn) for i in range(3)]
        M = acc[w]; M = (M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        n = M if N is None else N.astype(np.float32)
        c = np.ones((len(V), 3), np.float32); base = np.asarray(color, float) * (np.median(tint, 0) if tint is not None else 1)
        if shade and image is None:                                        # cel shading: see ramp()
            d = tone(n)
            if fold is not None: d = d - fold
            if under is not None: d = np.minimum(d, EDGE + (self.org[1] - V[:, 1] / self.K - under) * .02)
            q = 1 - (1 - shadow(base)) * (.55 + .45 * soft); k = tuple((q * 255).round().astype(int)); image = self.ramps.setdefault(k, ramp(q))
            U = np.stack([np.clip((d + .6) / 1.8, .004, .996), np.full(len(d), .5)], -1).astype(np.float32)
        if line_color is None:                                             # ink: a very dark version of the thing itself
            line_color = tuple(np.clip(base, 0, 1) ** 1.3 * .22 + [.05, .03, .05])
        line = np.asarray(line, float) * LINE
        if tint is not None:
            c = c * tint
        self.items.append(dict(name=name, V=V, N=n, F=F, U=U, C=c.astype(np.float32), image=image, color=color, mode=mode))
        if np.any(line):                                                           # drawn outline: a slightly larger shell, inside out
            self.items.append(dict(name=name + "_line", V=(V + M * np.reshape(line, (-1, 1))).astype(np.float32), N=-n, F=F[:, ::-1], U=None, C=None, image=None, color=line_color, mode="OPAQUE", single=True))

    def glb(self):
        blob, J = bytearray(), dict(asset={"version": "2.0", "generator": "Character Studio"}, extensionsUsed=["KHR_materials_unlit"], scene=0,
                                    scenes=[{"nodes": []}], nodes=[], meshes=[], accessors=[], bufferViews=[], materials=[], textures=[], images=[], samplers=[{"magFilter": 9729, "minFilter": 9987}])

        def view(b):
            blob.extend(b"\0" * (-len(blob) % 4)); J["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(b))); blob.extend(b)
            return len(J["bufferViews"]) - 1

        def acc(a, kind, comp):
            d = dict(bufferView=view(a.tobytes()), componentType=comp, count=a.size if kind == "SCALAR" else len(a), type=kind)
            if comp == 5123 and kind != "SCALAR": d["normalized"] = True
            if kind == "VEC3":
                d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
            J["accessors"].append(d); return len(J["accessors"]) - 1
        seen = {}; short = lambda a: (np.clip(a, 0, 1) * 65535).round().astype("<u2")
        lin = lambda c: [float(x) ** 2.2 for x in c]
        for i, m in enumerate(self.items):
            at = dict(POSITION=acc(m["V"].astype("<f4"), "VEC3", 5126)); f = np.array(lin(m["color"]) + [1])
            if m["mode"] != "BLEND" and not m["name"].endswith("_line"):         # unlit: only for viewers that light it all the same
                at["NORMAL"] = acc(m["N"].astype("<f4"), "VEC3", 5126)
            if m["U"] is not None:
                u = m["U"]; at["TEXCOORD_0"] = acc(short(u), "VEC2", 5123) if u.min() >= 0 and u.max() <= 1 else acc(u.astype("<f4"), "VEC2", 5126)
            if m["C"] is not None:
                c = np.c_[np.clip(m["C"][:, :3], 0, 1) ** 2.2, m["C"][:, 3:] if m["C"].shape[1] == 4 else np.ones(len(m["C"]))]
                if np.ptp(c, 0).max() < 1e-4: f = f * c[0]
                else: at["COLOR_0"] = acc(short(c), "VEC4", 5123)
            pbr = dict(baseColorFactor=[float(x) for x in f], metallicFactor=0, roughnessFactor=1)
            if m["image"] is not None:
                k = id(m["image"])
                if k not in seen:
                    o = io.BytesIO(); m["image"].save(o, "PNG", compress_level=4); J["images"].append(dict(bufferView=view(o.getvalue()), mimeType="image/png"))
                    J["textures"].append(dict(source=len(J["images"]) - 1, sampler=0)); seen[k] = len(J["textures"]) - 1
                pbr["baseColorTexture"] = dict(index=seen[k])
            J["materials"].append(dict(name=m["name"], pbrMetallicRoughness=pbr, alphaMode=m["mode"], doubleSided=not m.get("single", False), extensions={"KHR_materials_unlit": {}}))
            J["meshes"].append(dict(name=m["name"], primitives=[dict(attributes=at, indices=acc(m["F"].astype("<u2" if len(m["V"]) < 65535 else "<u4").ravel(), "SCALAR", 5123 if len(m["V"]) < 65535 else 5125), material=i)]))
            J["nodes"].append(dict(name=m["name"], mesh=i)); J["scenes"][0]["nodes"].append(i)
        blob.extend(b"\0" * (-len(blob) % 4)); J["buffers"] = [dict(byteLength=len(blob))]
        j = json.dumps(J).encode(); j += b" " * (-len(j) % 4)
        return struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)


def iris_picture(vrm, colors):
    """The template's iris outline filled with the drawing's colours."""
    t = np.asarray(vrm.image(9), np.float32); a = t[..., 3]
    out = np.zeros_like(t); out[..., :3] = colors["edge"]
    H, W = a.shape
    for x0, x1 in ((0, W // 2), (W // 2, W)):
        r, c = np.nonzero(a[:, x0:x1] > 128); c = c + x0
        cy, cx, ry, rx = (r.min() + r.max()) / 2, (c.min() + c.max()) / 2, np.ptp(r) / 2, np.ptp(c) / 2
        yy, xx = np.mgrid[0:H, x0:x1]; v = (yy - cy) / ry; u = (xx - cx) / rx; d = np.hypot(u, v)
        col = np.stack([np.interp(v, [-.9, -.2, .35, .9], [q[i] for q in (colors["top"], colors["mid"], colors["low"], colors["low"])]) for i in range(3)], -1)
        rays = 1 + .10 * np.sin(np.arctan2(v, u) * 26) * (d > .4)
        col = col * rays[..., None]
        glow = np.exp(-(((u) / .55) ** 2 + ((v - .55) / .3) ** 2))[..., None]
        col = col + (np.array(colors["glow"], float) - col) * glow * .7
        pupil = np.clip((.40 - np.hypot(u / .8, v)) / .07, 0, 1)[..., None]
        col = col * (1 - pupil) + np.array(colors["pupil"], float) * pupil
        rim = np.clip((d - .84) / .08, 0, 1)[..., None]
        col = col * (1 - rim) + np.array(colors["edge"], float) * rim
        out[:, x0:x1, :3] = col
    out[..., 3] = a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def gain(im, target):
    """Skin picture shifted to the drawing's skin colour."""
    a = np.asarray(im, np.float32).copy(); mid = np.median(a[300:700, 300:700, :3].reshape(-1, 3), 0)
    a[..., :3] = np.clip(a[..., :3] / mid, 0, 1.06) ** .5 * np.asarray(target, float)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def build(s, body=None):
    """s: measured numbers and choices (see head.json). body: (verts, faces, uvs, texture) of everything else."""
    vrm = Vrm(); K = s["m_per_px"]
    S = Scene(K, s["origin"]); mo = s.get("expression")
    f = fit_face(s["face"], finer(vrm.prim(0, 7, mo), 2)["V"]); S.fit = f.error
    dark = np.array(s["lash"]) / 255
    skin = gain(vrm.image(11), s["skin"])
    fr = s["fringe"]
    for k, name in ((7, "face"), (8, "ears")):
        m = finer(vrm.prim(0, k, mo), 2 if k == 7 else 1); P = f(m["V"])
        fade = 1 - np.clip((P[:, 1] - (fr["hem"] + 3)) / 1.6, 0, 1)        # shadow of the fringe
        tint = 1 - fade[:, None] * [.10, .22, .20] if k == 7 else np.full((len(P), 3), [.95, .86, .85])
        S.add(name, S.world(P), m["F"], m["U"], skin, shade=False, tint=tint, N=m["N"], line=.0011 * np.maximum(np.clip((np.abs(P[:, 0] - s["face"]["cx"]) - 27) / 6, 0, 1) * (P[:, 1] > s["face"]["eye_y"] + 14), np.clip((P[:, 1] - s["face"]["mouth_y"] - 7) / 5, 0, 1)) if k == 7 else .0008, line_color=(.30, .16, .16))
    e = s["face"]
    for k, name, im, col, mode in ((1, "eye_white", vrm.image(4), (1, 1, 1), "OPAQUE"), (5, "iris", iris_picture(vrm, s["iris"]), (1, 1, 1), "MASK"),
                                   (6, "eye_light", vrm.image(10), (1, 1, 1), "BLEND"), (2, "eye_line", vrm.image(5), dark, "BLEND"),
                                   (3, "lashes", vrm.image(7), dark, "BLEND"), (4, "brows", vrm.image(8), dark, "BLEND")):
        m = vrm.prim(0, k, None if k in (5, 6) else mo); V = m["V"].copy()
        if k in (5, 6):
            c = np.array([.041, 1.478]); V[:, :2] = np.stack([np.sign(V[:, 0]) * (c[0] + (np.abs(V[:, 0]) - c[0]) * e.get("iris", 1)), c[1] + (V[:, 1] - c[1]) * e.get("iris", 1)], 1)
        if k in (2, 3):                                                   # white strands of the picture -> solid ink
            a = np.asarray(im).copy(); a[..., :3] = 255; im = Image.fromarray(a)
        S.add(name, S.world(f(V, k not in (5, 6))), m["F"], m["U"], im, col, shade=False, mode=mode)
    # neck of the template body
    m = vrm.prim(1, 0); c = m["V"][m["F"]]
    F = m["F"][((c[..., 1] > 1.30) & (np.abs(c[..., 0]) < .062)).all(1)]
    P = f(m["V"], False, True); q = s["neck"]; P[:, 0] = s["face"]["cx"] + (P[:, 0] - s["face"]["cx"]) * q["w"]; P[:, 2] += q["dz"]
    S.add("neck", S.world(P), F, None, None, np.array(s["neck_color"]) / 255, shade=True)
    # hair
    L = PT.Loft(dict(rows=s["scalp"], square=2.15)); h = s["hair"]
    tex, bands = hair_texture(h["color"], h["shine"], 75, 290); tex = Image.fromarray(tex)
    rng = np.random.default_rng(h.get("seed", 4))
    H = {"scalp": L, "inner": PT.Loft(dict(rows=s["inner"], square=2.15))}
    q = s["skull"]; u = np.linspace(q["hem"][0][0], q["hem"][-1][0], 110); ff = np.linspace(0, 1, 40)[:, None]; I = H["inner"]
    P = I.point(np.broadcast_to(u, (40, 110)), I.at_y(75.3) + (I.at_y(PT.curve(q["hem"], u)) - I.at_y(75.3)) * ff, -3.5)
    S.add("hair_skull", S.world(P.reshape(-1, 3)), PT.triangles(P, False), None, None, np.array(h["color"]) / 255 * h.get("inside", .5), shade=False)
    u = np.linspace(0, 360, 145); cap = PT.curve(h["cap"], u)
    ff = np.linspace(0, 1, 40)[:, None]; t0 = L.at_y(75.3)
    P = L.point(np.broadcast_to(u, (40, 145)), t0 + (L.at_y(cap) - t0) * ff, -5)
    S.add("hair_under", S.world(P.reshape(-1, 3)), PT.triangles(P, False), None, None, np.array(h["color"]) / 255 * h.get("inside", .62), shade=False)

    def strands(name, items, L):
        V, F, U, T, n = [], [], [], [], 0
        for it in items:
            P, x = lock(L, **it); b = rng.integers(bands)
            V.append(P.reshape(-1, 3)); F.append(PT.triangles(P, True) + n); n += P.shape[0] * P.shape[1]
            v = (P[..., 1] - 75) / (290 - 75); T.append(np.full((P.shape[0] * P.shape[1], 3), (.84 if "under" in name else rng.uniform(.96, 1.0))))
            U.append(np.stack([(b + .02 + .96 * x) / bands, np.clip(v, .002, .998)], -1).reshape(-1, 2))
        V, F = S.world(np.concatenate(V)), np.concatenate(F)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        c = V.mean(0) * [1, 0, 1]
        if (fn * (V[F[:, 0]] - V[F].mean(1))).sum() < 0 and False: F = F[:, ::-1]
        S.add(name, V, F, np.concatenate(U), tex, tint=np.concatenate(T), line=h.get("line", .0009), line_color=h.get("line_color"), soft=h.get("soft", 1.0))

    def row(a, n, hem, lift, thick, slant=3, rough=1.5, overlap=.18, **k):
        """n locks of uneven width between two angles."""
        w = rng.uniform(.6, 1.4, n); e = a[0] + np.r_[0, np.cumsum(w)] / w.sum() * (a[1] - a[0]); out = []
        for i in range(n):
            o = (e[i + 1] - e[i]) * overlap; y = [float(PT.curve(hem, x)) + rng.uniform(-rough, rough) for x in (e[i], e[i + 1])]
            d = rng.uniform(-slant, slant); y = [y[0] + d, y[1] - d]
            out.append(dict(a0=e[i] - o, a1=e[i + 1] + o, top=75.3, hem=y, lift=lift + rng.uniform(0, 1.6), thick=thick * rng.uniform(.85, 1.15), **k))
        return out
    for g in h["rows"]:
        q = dict(g); name = q.pop("name"); on = H[q.pop("on", "scalp")]; mirror = q.pop("mirror", False); extra = q.pop("locks", None)
        items = [{"top": 75.3, **i} for i in extra] if extra else row(**q)
        strands(name + (".L" if mirror else ""), items, on)
        if mirror:
            strands(name + ".R", [dict(i, a0=-i["a1"], a1=-i["a0"], hem=i["hem"][::-1], lean=-i.get("lean", 0)) for i in items], on)
    if body is not None:
        V, F, U, t = body
        S.add("body", V.astype(np.float32), F, U, t, shade=True)
    return S
