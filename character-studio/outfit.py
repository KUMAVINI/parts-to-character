# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Clothes for template_head.py (prototype): parts from parts.py with real folds, clean colours, drawn
outlines, thin strings that lie on a surface, and the template's hands."""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from PIL import Image, ImageDraw

import engine
import parts as PT
import template_head as TH


def ridge(x, sharp=1.6):
    """Cloth folds: broad backs, narrow valleys. Period 1, range about -1..1."""
    return 1 - 2 * np.abs(np.sin(np.pi * x)) ** sharp


def outward(P):
    N = PT.normals(P, True); c = P.mean(1, keepdims=True)
    return np.where(((P - c) * N).sum(-1, keepdims=True) >= 0, N, -N)


def win(x, a, b, soft):
    return np.clip((x - a) / soft + .5, 0, 1) * np.clip((b - x) / soft + .5, 0, 1)


def fold(P, kind, split=None, waist=494, armpit=330, amount=1.0):
    """Displace a tube (nv, nu, 3). kind names the garment behaviour, the numbers are in pixels."""
    nv, nu = P.shape[:2]
    a = np.arange(nu)[None] / nu; f = np.arange(nv)[:, None] / ((split or nv) - 1)
    f = np.where(f > 1, 2 - f, f)                                         # turned-in lining follows the outside
    y = P[..., 1]; d = np.zeros((nv, nu))
    wob = .35 * np.sin(2 * np.pi * (a * 3 + .2)) + .25 * np.sin(2 * np.pi * (a * 5 + .7))
    if kind == "shirt":
        d += 2.2 * ridge(a * 15 + wob * 1.5 + (y - waist) * .004) * (win(y, waist - 32, waist + 66, 34) * .75)      # gathers at the waist
        d += 3.4 * np.exp(-((y - waist + 22) / 17) ** 2) - 3.0 * np.exp(-((y - waist - 1) / 4) ** 2)             # blouses over the band
        side = np.abs(((a * 360 + 180) % 360) - 180)                                               # 0 front, 180 back
        q = np.minimum(np.abs(side - 90), 90) / 90                                                 # 0 under the arm
        d += 2.8 * ridge((y - armpit) / 46 + q * 1.5 + .1, 1.5) * win(y, armpit + 15, waist - 49, 36) * np.clip(1.0 - q * 1.25, 0, 1)
    elif kind == "sleeve":
        d += (0.6 + 4.2 * f ** 1.4) * ridge(a * 9 + wob * 1.3 + f * .25) * np.clip(f * 3, 0, 1) * .8
        d += 1.6 * ridge(f * 3.2 + np.sin(2 * np.pi * a) * .4, 1.2) * win(f, .1, .6, .3)
    elif kind == "arm":
        for c in (.40, .47, .54):
            d += .9 * np.exp(-((f - c - .02 * np.sin(2 * np.pi * a + c * 40)) / .012) ** 2)
        for c in (.86, .90, .94):
            d += .8 * np.exp(-((f - c - .01 * np.sin(2 * np.pi * a + c * 60)) / .010) ** 2)
    elif kind == "boot":
        for c in (1022, 1032, 1043):
            d += 1.5 * np.exp(-((y - c - 3 * np.sin(2 * np.pi * a + c)) / 3.4) ** 2)
    return P + outward(P) * d[..., None] * amount


def drape(P, angles, cx=383):
    """The hood: rolls along the neck edge, V folds down the back."""
    nv, nu = P.shape[:2]
    f = np.linspace(0, 1, nv)[:, None]; u = np.linspace(*angles, nu)[None]
    if angles[1] < 90:                                                    # a frill: waves that open towards the hem
        a = (u - angles[0]) / (angles[1] - angles[0]); c = np.array([cx, 0, 185]); o = (P - c) * [1, 0, 1]
        o /= np.maximum(np.linalg.norm(o, axis=-1, keepdims=True), 1e-6)
        return P + o * (3.4 * np.sin(2 * np.pi * (a * 6.5 + .1 * np.sin(a * 9))) * np.clip(f, 0, 1) ** .8 + 3 * f)[..., None]
    back = np.exp(-((u - 180) / 62) ** 2); q = np.abs(u - 180) / 60
    c = np.array([cx, 0, 185]); o = (P - c) * [1, 0, 1]; o /= np.maximum(np.linalg.norm(o, axis=-1, keepdims=True), 1e-6)
    d = 4.6 * ridge(f * 2.6 + .12 * np.sin(np.radians(u) * 3) + .1, 1.3) * (1 - f) ** 1.1 * (1 - back * .5)
    d += 5.0 * ridge(f * 2.7 + q * .85 + .15, 1.25) * back * np.clip(f * 5, 0, 1) * (1 - .6 * f)
    e = np.minimum(np.minimum(f, 1 - f) * 8, 1) * np.minimum(np.minimum(np.arange(nu), np.arange(nu)[::-1])[None] / 6, 1)
    return P + o * (d * e)[..., None]


def creases(P, wrap, soft):
    """Light lost in folds: the side turned from the light and the valleys, against the smoothed cloth."""
    m = ["nearest", "wrap" if wrap else "nearest"]
    Q = np.stack([ndi.gaussian_filter(P[..., j], [soft * .6, soft], mode=m) for j in range(3)], -1)
    A, B = PT.normals(P, wrap), PT.normals(Q, wrap)
    c = P.mean(1, keepdims=True) if wrap else np.array([383, P[..., 1].mean(), 180.0])
    B = np.where(((Q - c) * B * [1, 0, 1]).sum(-1, keepdims=True) >= 0, B, -B); A = np.where((A * B).sum(-1, keepdims=True) >= 0, A, -A)
    side = np.cross(B, [0, 1.0, 0]); side /= np.maximum(np.linalg.norm(side, axis=-1, keepdims=True), 1e-6)
    turn = (A * side).sum(-1) + .7 * (A - B)[..., 1]; low = -((P - Q) * B).sum(-1)
    st = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
    return .85 * np.maximum(st(turn, .05, .45), .8 * st(low, .3, 1.3)) - .06


def on(L, x, y, lift=0.0):
    """Point of a loft's front at picture position x, y."""
    q = L.f(L.at_y(np.asarray(y, float))); xc = (q[..., 1] + q[..., 2]) / 2; a = (q[..., 2] - q[..., 1]) / 2
    z = q[..., 5] + (q[..., 4] - q[..., 5]) * np.clip(1 - np.clip(np.abs(x - xc) / a, 0, .999) ** L.n, 0, 1) ** (1 / L.n)
    return np.stack([np.broadcast_to(x, z.shape), np.broadcast_to(y, z.shape), z + lift], -1)


def net(line, skin, size=128):
    """One diamond of a fishnet, tiles in both directions."""
    im = Image.new("RGB", (size * 4, size * 4), tuple(skin)); g = ImageDraw.Draw(im); s = size * 4; w = int(s * .085)
    for a, b in (((0, s / 2), (s / 2, 0)), ((s / 2, 0), (s, s / 2)), ((s, s / 2), (s / 2, s)), ((s / 2, s), (0, s / 2))):
        g.line([a, b], fill=tuple(line), width=w)
    return im.resize((size, size), Image.LANCZOS)


def pattern(P, layers, color, cx, pad=.015):
    """Picture of a tube's surface. Layers in order, later ones on top:
    net [line colour, period, width]; ribs; stripes (tapering bands across a limb); beyond (a colour from some height
    or some share of the length on, with a jagged edge); vee (a neckline)."""
    nv, nu = P.shape[:2]; Q = np.concatenate([P, P[:, :1]], 1)
    girth = np.linalg.norm(np.diff(Q, axis=1), axis=-1).sum(1).mean()
    long = np.linalg.norm(np.diff(P.mean(1), axis=0), axis=1).sum()
    H, W = (int(np.clip(k * 3, 64, 1536)) for k in (long, girth))         # square texels, or mipmaps blur one way
    rows = []
    for l in layers:
        k = l["kind"]; g = l.get
        a = {"net": lambda: [l["period"], l["width"], g("stretch", .8), 0, 0], "ribs": lambda: [l["period"], l["width"], 0, 0, 0],
             "stripes": lambda: [l["period"], l["width"], g("from", .25), g("reach", .5), 0],
             "beyond": lambda: [l.get("at_y", l.get("at")), float("at_y" in l), g("jag", 0), g("teeth", 14), g("soft", 1.5)], "vee": lambda: [l["at"], l["slope"], cx, 0, 0], "light": lambda: [TH.EDGE, l["under"], 0, 0, 0]}[k]()
        rows.append([("net", "ribs", "stripes", "beyond", "vee", "light").index(k), *l["color"], *g("y", [-1e4, 1e4]), *a])
    return Image.fromarray(engine.pattern(P, W, H, color, rows, pad))


def hand(vrm, wrist, tip, scale=1.0):
    """The template's hand laid from wrist to finger tips (picture pixels). -> points, faces, 0..1 along the hand"""
    m = vrm.prim(1, 2); V = m["V"]; x0 = .535
    F = m["F"][(V[m["F"]][..., 0] > x0).all(1)]; ix, F = np.unique(F.ravel(), return_inverse=True); V = V[ix].astype(float); F = F.reshape(-1, 3)
    c = V[V[:, 0] < x0 + .012].mean(0); L = V[:, 0].max() - c[0]
    w, t = np.asarray(wrist, float), np.asarray(tip, float); X = t - w; k = np.linalg.norm(X) / L; X /= np.linalg.norm(X)
    Z = np.array([0, 0, 1.0]) - X * X[2]; Z /= np.linalg.norm(Z); Y = np.cross(X, Z)          # y of the picture runs down
    Y = -Y if Y[1] > 0 else Y
    q = (V - c) * k * [1, scale, scale]
    return w + q[:, :1] * X + q[:, 1:2] * Y + q[:, 2:] * Z, F, (V[:, 0] - c[0]) / L


def dress(S, spec, vrm):
    """Add every garment of spec["parts"] (parts.py kinds plus: fold, tint rows, on-surface strings)."""
    ps = PT.build(spec); gs = PT.mesh(ps, spec); lofts = {p["name"]: PT.Loft(p) for p in spec["parts"] if p["kind"] == "loft"}
    line = spec.get("line", .0011)
    for i, p in enumerate(ps):
        s = p.spec; V, F, U, T, FO, n = [], [], [], [], [], 0
        for g in PT.out_of(gs, i):
            P = g["P"]
            if s.get("fold"):
                P = fold(P, s["fold"], g["split"], s.get("waist", 494), s.get("armpit", 330), s.get("fold_amount", 1)) if g["wrap"] else drape(P, s["angles"], spec["center"])
            nv, nu = P.shape[:2]; r = np.arange(nv)[:, None].repeat(nu, 1)
            fo = np.zeros((nv, nu)); t = np.ones((nv, nu, 3)) * (1 if g["f"] == 1 else .62)
            if g["split"]:
                t[r > g["split"]] = .5
            if s.get("crease") and g["f"] == 1:
                k = creases(P[:g["split"] or nv], g["wrap"], s["crease"]); fo[:len(k)] = k * s.get("fold_shadow", 1)
            if s.get("border") and g["f"] == 1:                             # coloured border at the hem
                t[r >= nv - s["border"][3]] = np.array(s["border"][:3]) / np.array(s["color"], float)
            if "skin_above" in s:                                         # bare chest over the neckline
                sk = np.array(s["skin_above"]) / np.array(s["color"], float)
                nl = s.get("neckline", [260, .72])
                t[(P[..., 1] < nl[0] + np.abs(P[..., 0] - spec["center"]) * nl[1]) & (P[..., 2] > spec["depth0"])] = sk
            W = np.concatenate([P, P[:, :1]], 1) if g["wrap"] else P; t = np.concatenate([t, t[:, :1]], 1) if g["wrap"] else t
            V.append(W.reshape(-1, 3)); T.append(t.reshape(-1, 3)); FO.append((np.concatenate([fo, fo[:, :1]], 1) if g["wrap"] else fo).ravel())
            vv, uu = np.meshgrid(np.linspace(0, 1, nv), np.linspace(0, 1, W.shape[1]), indexing="ij")
            vv = .015 + .97 * vv if "pattern" in s else vv
            U.append(np.stack([uu, vv], -1).reshape(-1, 2) * s.get("tile", [1, 1]))
            c = g["F"] % nu; rr = g["F"] // nu
            if g["wrap"]:
                seam = (c.max(1) - c.min(1) == nu - 1) & (np.ptp(rr, 1) > 0); c = np.where(seam[:, None] & (c == 0), nu, c)
            F.append(rr * W.shape[1] + c + n); n += W.shape[0] * W.shape[1]
        V, F = S.world(np.concatenate(V)), np.concatenate(F)
        if s.get("mirror") and p.name.endswith(".R"):
            pass                                                          # PT.mesh already turned the faces outwards
        im = net(*s["net"]) if "net" in s else None
        if "pattern" in s:
            im = pattern(PT.out_of(gs, i)[0]["P"], [*s["pattern"], {"kind": "light", "color": TH.shadow(np.array(s["color"]) / 255), "under": s.get("under", -1e5)}], s["color"], spec["center"])
        S.add(p.name, V, F, np.concatenate(U) if im is not None else None, im, (1, 1, 1),
              tint=np.concatenate(T) * (1 if im is not None else np.array(s["color"]) / 255), line=0 if s.get("no_line") else line * s.get("line", 1), soft=s.get("soft", 1.0), fold=np.concatenate(FO), under=s.get("under"))
    for q in spec.get("strings", ()):                                     # tubes on a surface, given in x, y only
        L = lofts[q["on"]]
        paths = q["paths"] if "paths" in q else zigzag(**q["lace"])
        V, F, n = [], [], 0
        for side in ((1, -1) if q.get("mirror") else (1,)):
            for path in paths:
                a = np.array(path, float); a = np.stack([np.interp(np.linspace(0, len(a) - 1, 6 * (len(a) - 1) + 1), np.arange(len(a)), a[:, j]) for j in range(2)], 1)
                C = on(L, a[:, 0], a[:, 1], q.get("lift", 1.5))
                sp = dict(center=spec["center"], parts=[dict(name="s", kind="limb", points=[list(c) + [q["r"], q.get("rz", q["r"])] for c in C], res=[len(C) * 2, 10])])
                P = PT.build(sp)[0].grids[0][0]
                f = PT.triangles(P, True)
                P = P.reshape(-1, 3)
                if side == -1:
                    P = P * [-1, 1, 1] + [2 * spec["center"], 0, 0]
                w = S.world(P); fn = np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]])
                if (w[f[:, 0]] * fn).sum() < 0: f = f[:, ::-1]
                V.append(w); F.append(f + n); n += len(w)
        S.add(q["name"], np.concatenate(V), np.concatenate(F), None, None, np.array(q["color"]) / 255, line=line * q.get("line", .6))
    if "hands" not in spec:
        return
    h = spec["hands"]
    P, F, along = hand(vrm, h["wrist"], h["tip"], h.get("thick", 1))
    for side, n in ((1, "hand.L"), (-1, "hand.R")):
        Q = P if side == 1 else P * [-1, 1, 1] + [2 * spec["center"], 0, 0]
        V = S.world(Q); f = F
        c = V.mean(0); fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        if ((V[f[:, 0]] - c) * fn).sum() < 0: f = f[:, ::-1]
        glove = np.array(h["glove"]) / np.array(h["skin"], float)
        t = np.where((along < h["glove_to"])[:, None], glove, 1.0)
        fa = along[f].max(1) < h["glove_to"]                              # a clean edge: the two colours share no vertex
        for part, sel, col in (("glove", fa, h["glove"]), ("fingers", ~fa, h["skin"])):
            S.add(n.replace("hand", part), V, f[sel], None, None, np.array(col) / 255, line=line * .7)


def zigzag(x, half, y0, y1, n):
    """Crossed lacing around x."""
    y = np.linspace(y0, y1, n + 1); out = []
    for i in range(n):
        out += [[[x - half, y[i]], [x + half, y[i + 1]]], [[x + half, y[i]], [x - half, y[i + 1]]]]
    return out
