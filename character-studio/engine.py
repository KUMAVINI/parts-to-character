# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""ctypes binding to the Rust crate `crates/sculta-image` (built on sculta-core).

Build it with build_engine.bat; the DLL goes to character-studio/bin/. All 3D work happens there:
field, watertight extraction, smoothing, Sculta's decimation / checks / UV unwrap, texture baking,
rendering and export."""
from __future__ import annotations

import ctypes as C
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
NAME = {"win32": "sculta_image.dll", "darwin": "libsculta_image.dylib"}.get(sys.platform, "libsculta_image.so")
DLL = HERE / "bin" / NAME
VERSION = 4

_F = C.POINTER(C.c_float)


class _Grid(C.Structure):
    _fields_ = [("nx", C.c_uint32), ("ny", C.c_uint32), ("nz", C.c_uint32), ("s", C.c_float),
                ("org", C.c_float * 3), ("sigma", C.c_float), ("smooth_iters", C.c_uint32),
                ("target_faces", C.c_uint32), ("keep", C.c_float), ("unwrap", C.c_uint32)]


class _Camera(C.Structure):
    _fields_ = [("yaw", C.c_float), ("pitch", C.c_float), ("w", C.c_uint32), ("h", C.c_uint32),
                ("scale", C.c_float), ("cx", C.c_float), ("foot_v", C.c_float)]


class _Silhouette(C.Structure):
    _fields_ = [("cam", _Camera), ("dist", _F)]


class _View(C.Structure):
    _fields_ = [("cam", _Camera), ("weight", C.c_float), ("tolerance", C.c_float),
                ("rgb", _F), ("low", _F), ("alpha", _F)]


_lib = None


def available() -> bool:
    return DLL.exists()


def _load():
    global _lib
    if _lib is None:
        if not DLL.exists():
            raise RuntimeError(f"{DLL} is missing: run build_engine.bat (needs Rust, https://rustup.rs).")
        lib = C.CDLL(str(DLL))
        lib.si_version.restype = C.c_uint32
        if lib.si_version() != VERSION:
            raise RuntimeError("sculta_image is out of date: run build_engine.bat")
        lib.si_sculpt.restype = C.c_void_p
        lib.si_sculpt.argtypes = [C.POINTER(_Grid), _F, _F, _F, _F, C.POINTER(_Silhouette), C.c_size_t,
                                  C.c_char_p, C.c_size_t]
        lib.si_organic.restype = C.c_void_p
        lib.si_organic.argtypes = [C.POINTER(_Grid), _F, C.c_size_t, C.c_char_p, C.c_size_t]
        lib.si_pattern.argtypes = [_F, C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t, C.c_float, _F, _F, C.c_size_t, C.c_void_p]
        lib.si_mesh.restype = C.c_void_p
        lib.si_mesh.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, C.c_size_t,
                                C.c_void_p, C.c_uint32]
        lib.si_bake.argtypes = [C.c_void_p, C.POINTER(_View), C.c_size_t, C.c_uint32]
        lib.si_render.argtypes = [C.c_void_p, C.POINTER(_Camera), C.c_uint32, C.c_float, C.c_void_p]
        lib.si_get.restype = C.c_int64
        lib.si_get.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_size_t, C.c_double]
        lib.si_out.restype = C.c_void_p
        lib.si_out.argtypes = [C.c_void_p, C.POINTER(C.c_size_t)]
        lib.si_free.argtypes = [C.c_void_p]
        _lib = lib
    return _lib


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(a, np.float32)


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(_F)


def camera(yaw_deg: float, w: int, h: int, scale: float, cx: float, foot_v: float, pitch_deg: float = 0.0):
    return _Camera(np.radians(yaw_deg), np.radians(pitch_deg), w, h, scale, cx, foot_v)


class Model:
    """A finished mesh living on the Rust side."""

    def __init__(self, handle):
        self._h = handle
        self.info = json.loads(self._get("info"))

    def __del__(self):
        if getattr(self, "_h", None) and _lib is not None:
            _lib.si_free(self._h)
            self._h = None

    def _get(self, what: str, png: bytes = b"", smooth_deg: float = 180.0) -> bytes:
        lib = _load()
        n = lib.si_get(self._h, what.encode(), png, len(png), smooth_deg)
        size = C.c_size_t()
        p = lib.si_out(self._h, C.byref(size))
        data = C.string_at(p, size.value) if size.value else b""
        if n < 0:
            raise ValueError(data.decode("utf-8", "replace"))
        return data

    @property
    def verts(self) -> np.ndarray:
        return np.frombuffer(self._get("verts"), np.float32).reshape(-1, 3)

    @property
    def faces(self) -> np.ndarray:
        return np.frombuffer(self._get("faces"), np.uint32).reshape(-1, 3)

    def texture(self) -> Image.Image | None:
        t = np.frombuffer(self._get("texture"), np.uint8)
        if not len(t):
            return None
        n = int(round((len(t) / 3) ** 0.5))
        return Image.fromarray(t.reshape(n, n, 3))

    def bake(self, views: list, size: int = 2048):
        """views: [{cam, weight, tolerance, rgb (H, W, 3), low (H, W, 3), alpha (H, W)}]"""
        arr, keep = (_View * len(views))(), []
        for i, v in enumerate(views):
            rgb, low = (_f32(np.moveaxis(v[k], -1, 0)) for k in ("rgb", "low"))
            alpha = _f32(v["alpha"])
            keep += [rgb, low, alpha]
            arr[i] = _View(v["cam"], v.get("weight", 1.0), v.get("tolerance", 0.0), _ptr(rgb), _ptr(low), _ptr(alpha))
        code = _load().si_bake(self._h, arr, len(views), size)
        if code:
            raise RuntimeError(f"texture baking failed ({code})")

    def render(self, yaw: float, w: int, h: int, scale: float, cx=None, foot_v=None, pitch: float = 0.0,
               textured: bool = True, shade: float = 0.35) -> np.ndarray:
        """RGBA (h, w, 4). yaw as in body.VIEW_YAW."""
        out = np.zeros((h, w, 4), np.uint8)
        cam = camera(yaw, w, h, scale, w / 2 if cx is None else cx, h * 0.95 if foot_v is None else foot_v, pitch)
        if _load().si_render(self._h, C.byref(cam), int(textured), shade, out.ctypes.data):
            raise RuntimeError("render failed")
        return out

    def export(self, fmt: str, smooth_deg: float = 180.0) -> bytes:
        """glb (textured), stl, obj, 3mf or step, written by Sculta."""
        png = b""
        if fmt == "glb":
            t = self.texture()
            if t is not None:
                buf = io.BytesIO()
                # rows here follow v upward from row 0, a PNG's rows go down
                t.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(buf, "PNG", compress_level=3)
                png = buf.getvalue()
        return self._get(fmt, png, smooth_deg)


def sculpt(outline, mid, front2, back2, s: float, org, nz: int, sils: list = (), sigma: float = 0.8,
           smooth_iters: int = 8, target_faces: int = 60000, keep: float = 0.01, unwrap: bool = True) -> Model:
    """(ny, nx) maps, row 0 at the BOTTOM: signed outline distance and middle sheet in metres, squared
    height of the front and back surface over the sheet in m^2 (negative outside). sils: [(camera, signed distance m)]."""
    lib = _load()
    o, m, f, b = _f32(outline), _f32(mid), _f32(front2), _f32(back2)
    ny, nx = o.shape
    g = _Grid(nx, ny, nz, s, (C.c_float * 3)(*org), sigma, smooth_iters, target_faces, keep, int(unwrap))
    arr, hold = (_Silhouette * max(1, len(sils)))(), []
    for i, (cam, d) in enumerate(sils):
        d = _f32(d); hold.append(d)
        arr[i] = _Silhouette(cam, _ptr(d))
    err = C.create_string_buffer(512)
    h = lib.si_sculpt(C.byref(g), _ptr(o), _ptr(m), _ptr(f), _ptr(b), arr, len(sils), err, len(err))
    if not h:
        raise ValueError(err.value.decode("utf-8", "replace") or "sculpt failed")
    return Model(h)


def cone(a, b, ra, rb=None, k=3.0, cut=False):
    """Clay primitive: a round cone from a to b."""
    return [0, float(cut), k, 0, *a, *b, ra, ra if rb is None else rb, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1]


def ball(c, r, k=3.0, cut=False, axes=None):
    """Clay primitive: an ellipsoid; axes = its three directions (rows), default x, y, z."""
    m = np.eye(3) if axes is None else np.asarray(axes, float)
    return [1, float(cut), k, 0, *c, 0, 0, 0, 1, 1, *m.ravel(), *(r if np.ndim(r) else (r, r, r))]


def organic(prims, step=1.0, smooth_iters=4, target_faces=20000) -> Model:
    """Clay primitives, in order, melted into one closed mesh by the Rust side. Any unit, right-handed."""
    p = np.array(prims, np.float32)
    lo, hi = [], []
    for q in p:
        if q[1] > .5:
            continue
        r = max(q[10], q[11]) if q[0] < .5 else np.abs(q[12:21].reshape(3, 3).T * q[21:24]).sum(1)
        ends = q[4:10].reshape(2, 3) if q[0] < .5 else q[4:7][None]
        lo.append((ends - r - q[2] / 4).min(0)); hi.append((ends + r + q[2] / 4).max(0))
    lo, hi = np.min(lo, 0) - 3 * step, np.max(hi, 0) + 3 * step
    n = np.ceil((hi - lo) / step).astype(int) + 1
    g = _Grid(*(int(v) for v in n), step, (C.c_float * 3)(*lo), 0.0, smooth_iters, target_faces, .01, 0)
    lib, err = _load(), C.create_string_buffer(512)
    h = lib.si_organic(C.byref(g), _ptr(p), len(p), err, len(err))
    if not h:
        raise ValueError(err.value.decode("utf-8", "replace") or "organic failed")
    return Model(h)


def pattern(P, w, h, base, layers, pad=0.0) -> np.ndarray:
    """RGB (h, w, 3) drawn on a tube of points (nv, nu, 3). layers: rows of 11 numbers, see pattern.rs."""
    p, b = _f32(P), _f32(base); l = np.array(layers, np.float32).reshape(-1, 11); out = np.zeros((h, w, 3), np.uint8)
    if _load().si_pattern(_ptr(p), p.shape[0], p.shape[1], w, h, pad, _ptr(b), _ptr(l), len(l), out.ctypes.data):
        raise RuntimeError("pattern failed")
    return out


def from_mesh(verts, normals, faces, uvs=None, texture=None) -> Model:
    """Any triangle mesh as a Model, for rendering (uvs: (nf, 3, 2), texture: square RGB uint8)."""
    v, n = _f32(verts), _f32(normals)
    f = np.ascontiguousarray(faces, np.uint32)
    u = None if uvs is None else _f32(uvs)
    t = None if texture is None else np.ascontiguousarray(texture, np.uint8)
    ad = lambda a: None if a is None else a.ctypes.data
    return Model(_load().si_mesh(ad(v), ad(n), len(v), ad(f), ad(u), len(f), ad(t), 0 if t is None else t.shape[0]))
