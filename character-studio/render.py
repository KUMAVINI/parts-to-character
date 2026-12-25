# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Orthographic z-buffer render of a block GLB (or trimesh) from a few angles, without a browser or GPU.
Used to show the result to the reviewer model (review.py) and for checks. Smooth shading from the GLB's
own vertex normals when it carries them."""
from __future__ import annotations

import json
import struct

import numpy as np
import trimesh
from PIL import Image


def _glb_normals(path) -> np.ndarray | None:
    b = open(path, "rb").read()
    jl = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(b[20:20 + jl])
    binary = b[20 + jl + 8:]
    att = j["meshes"][0]["primitives"][0]["attributes"]
    if "NORMAL" not in att:
        return None
    a = j["accessors"][att["NORMAL"]]
    bv = j["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(binary, np.float32, a["count"] * 3, off).reshape(-1, 3)


def render(mesh, angles=(0, 45, 90, 135, 180), px: int = 384, clay: bool = False,
           height: float | None = None, foot: float = 0.97, toon: bool = False) -> Image.Image:
    """mesh: a GLB path or a trimesh with vertex colours (and optionally vertex normals).
    Returns the views side by side; angle = turning the model by that many degrees about Y.
    toon: light in three flat steps and dark outlines where the depth jumps, as the viewer's toon mode."""
    if isinstance(mesh, trimesh.Trimesh):
        m, VN = mesh, (mesh.vertex_normals if "vertex_normals" in mesh._cache else None)
    else:
        m = trimesh.load(mesh, force="mesh", process=False)
        VN = _glb_normals(mesh)
        if VN is not None and len(VN) != len(m.vertices):
            VN = None
    V, F = m.vertices, m.faces
    C = m.visual.vertex_colors[:, :3].astype(np.float32)
    if clay:
        C = np.full_like(C, 215.0)
    H = height or float(V[:, 1].max()) * 1.09
    light = np.array([0.4, 0.6, 0.7]); light /= np.linalg.norm(light)
    k = px / H
    W = int(px * 0.75)
    tiles = []
    for ang in angles:
        a = np.radians(ang)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        P = V @ R.T
        FN = m.face_normals @ R.T
        VNr = VN @ R.T if VN is not None else None
        img = np.full((px, W, 3), 45, np.float32)
        zb = np.full((px, W), -1e9)
        tri = P[F]
        us = np.linspace(0, 1, 5)
        for i in range(len(us)):
            for j in range(len(us) - i):
                b = np.array([us[i], us[j], 1 - us[i] - us[j]])
                p = (tri * b[None, :, None]).sum(1)
                u = np.round(W / 2 + p[:, 0] * k).astype(int)
                v = np.round(px * foot - p[:, 1] * k).astype(int)
                ok = (u >= 0) & (u < W) & (v >= 0) & (v < px)
                u, v, z, idx = u[ok], v[ok], p[ok, 2], np.nonzero(ok)[0]
                order = np.argsort(z)
                u, v, z, idx = u[order], v[order], z[order], idx[order]
                better = z > zb[v, u]
                u, v, z, idx = u[better], v[better], z[better], idx[better]
                zb[v, u] = z
                if VNr is not None:
                    n = (VNr[F[idx]] * b[None, :, None]).sum(1)
                    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
                else:
                    n = FN[idx]
                shade = 0.45 + 0.55 * np.clip(n @ light, 0, 1)
                if toon:
                    shade = np.select([shade < 0.62, shade < 0.85], [0.72, 0.88], 1.0)
                img[v, u] = C[F[idx, 0]] * shade[:, None]
        if toon:
            from scipy import ndimage as ndi
            fg = zb > -1e8
            zz = np.where(fg, zb, zb[fg].min() - 1.0 if fg.any() else 0.0)
            jump = (ndi.maximum_filter(zz, 3) - ndi.minimum_filter(zz, 3)) > 0.03
            edge = (jump | (fg & ~ndi.binary_erosion(fg))) & fg | (ndi.binary_dilation(fg) & ~fg)
            img[edge] = (42, 32, 38)
        tiles.append(img)
    return Image.fromarray(np.clip(np.concatenate(tiles, 1), 0, 255).astype(np.uint8))
