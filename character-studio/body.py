# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Reference body (dummy doll) from a VRM model - by default the VRoid CC0 sample "Sendagaya Shino".

The body does two jobs:
  1. its orthographic depth maps (front / back / side) condition image generation, so all three
     images share one body, one pose and one known camera;
  2. its signed distance field tells the block builder where the body is (clothes and hair are
     only allowed near it) and is the metric reference for calibrating the monocular depth maps.

World: metres, Y up, facing +Z, feet on y = 0, centred on x = z = 0.
The character's right side is -X (image left in the front view).
"""
from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import trimesh
from PIL import Image

IMG_W, IMG_H = 832, 1216
DEFAULT_VRM = Path(__file__).resolve().parent / "models" / "mannequin" / "Sendagaya_Shino.vrm"


@dataclass
class BodyParams:
    height_m: float = 1.6
    arm_angle: float = 40.0     # degrees out from vertical (the VRM rest pose is a T-pose = 90)
    leg_spread: float = 4.0     # degrees out from vertical


# Views by camera yaw (degrees). The camera sits in direction d = (sin yaw, 0, cos yaw) from the
# body and its image-right axis is e = (cos yaw, 0, -sin yaw):
#   front 0: image-right = +X;  side -90: camera on -X (the character's right), body faces image-right;
#   back 180.  The diagonals sit between them on the character's right-hand side; the left-hand side
#   is covered by mirroring those images (colour only).
VIEW_YAW = {"front": 0.0, "front3q": -45.0, "side": -90.0, "back3q": -135.0, "back": 180.0}


@dataclass
class Frame:
    """Orthographic camera shared by every view: world metres -> image pixels."""
    scale: float                # px per metre
    cx: float = IMG_W / 2
    foot_v: float = IMG_H * 0.95

    def project(self, yaw: float, x, y, z):
        """-> (u, v, depth toward the camera in metres) for a camera at `yaw` degrees."""
        a = np.radians(yaw)
        c, s = np.cos(a), np.sin(a)
        return (self.cx + (x * c - z * s) * self.scale, self.foot_v - y * self.scale, x * s + z * c)

    def front(self, x, y):
        return self.cx + x * self.scale, self.foot_v - y * self.scale

    def back(self, x, y):
        return self.cx - x * self.scale, self.foot_v - y * self.scale

    def side(self, z, y):       # camera on -X looking +X: the body faces image-right
        return self.cx + z * self.scale, self.foot_v - y * self.scale


# ------------------------------------------------------------------ glTF / VRM reading
_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class _Gltf:
    def __init__(self, path: Path):
        b = path.read_bytes()
        if b[:4] != b"glTF":
            raise ValueError(f"{path.name} is not a binary glTF/VRM file")
        off, self.j, self.bin = 12, None, b""
        while off < len(b):
            ln, kind = struct.unpack_from("<II", b, off)
            chunk = b[off + 8: off + 8 + ln]
            if kind == 0x4E4F534A:
                self.j = json.loads(chunk)
            elif kind == 0x004E4942:
                self.bin = chunk
            off += 8 + ln

    def accessor(self, i: int) -> np.ndarray:
        a = self.j["accessors"][i]
        bv = self.j["bufferViews"][a["bufferView"]]
        dt = np.dtype(_CT[a["componentType"]])
        nc = _NC[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * nc
        n = a["count"]
        raw = np.frombuffer(self.bin, dtype=np.uint8, count=stride * (n - 1) + dt.itemsize * nc, offset=start)
        out = np.lib.stride_tricks.as_strided(raw, shape=(n, dt.itemsize * nc), strides=(stride, 1))
        out = np.ascontiguousarray(out).view(dt).reshape(n, nc)
        if a.get("normalized") and dt.kind in "iu":
            out = out.astype(np.float32) / np.iinfo(dt).max
        return out

    def global_matrices(self) -> list[np.ndarray]:
        nodes = self.j["nodes"]
        G = [None] * len(nodes)
        parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}

        def local(n):
            if "matrix" in n:
                return np.array(n["matrix"], np.float64).reshape(4, 4).T
            t = np.array(n.get("translation", [0, 0, 0]), np.float64)
            x, y, z, w = n.get("rotation", [0, 0, 0, 1])
            s = np.array(n.get("scale", [1, 1, 1]), np.float64)
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            M = np.eye(4); M[:3, :3] = R * s; M[:3, 3] = t
            return M

        def get(i):
            if G[i] is None:
                G[i] = local(nodes[i]) if i not in parent else get(parent[i]) @ local(nodes[i])
            return G[i]

        return [get(i) for i in range(len(nodes))]


def _rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


# ------------------------------------------------------------------ body
class Body:
    def __init__(self, p: BodyParams | None = None, path: Path | None = None):
        self.p = p = p or BodyParams()
        path = Path(path or DEFAULT_VRM)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing - run download_models.py")
        g = _Gltf(path)
        j = g.j
        vrm = j.get("extensions", {}).get("VRM")
        if not vrm:
            raise ValueError("Only VRM 0.x files are supported")
        self.meta = vrm.get("meta", {})
        bones = {hb["bone"]: hb["node"] for hb in vrm["humanoid"]["humanBones"]}
        Gm = g.global_matrices()
        flip = np.diag([-1.0, 1.0, -1.0])                    # VRM 0.x faces -Z -> turn to +Z
        joint_pos = {name: flip @ Gm[n][:3, 3] for name, n in bones.items()}

        # skinned Face + Body meshes; hair is left out (hair comes from the images)
        V, F, Jn, W, base = [], [], [], [], 0
        for node in j["nodes"]:
            if "mesh" not in node or "skin" not in node:
                continue
            mesh = j["meshes"][node["mesh"]]
            if "hair" in (mesh.get("name") or "").lower():
                continue
            joints = np.asarray(j["skins"][node["skin"]]["joints"])
            for prim in mesh["primitives"]:
                at = prim["attributes"]
                pos = g.accessor(at["POSITION"]).astype(np.float64)
                V.append(pos @ flip.T)
                F.append(g.accessor(prim["indices"]).reshape(-1, 3).astype(np.int64) + base)
                Jn.append(joints[g.accessor(at["JOINTS_0"]).astype(np.int64)])
                W.append(g.accessor(at["WEIGHTS_0"]).astype(np.float64))
                base += len(pos)
        V, F, Jn, W = np.concatenate(V), np.concatenate(F), np.concatenate(Jn), np.concatenate(W)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)

        # pose: rotate the limb subtrees about their root joints (linear blend skinning)
        children = {i: n.get("children", []) for i, n in enumerate(j["nodes"])}

        def subtree(root):
            out, stack = set(), [root]
            while stack:
                k = stack.pop(); out.add(k); stack += children.get(k, [])
            return out

        n_nodes = len(j["nodes"])
        Rm = np.tile(np.eye(3), (n_nodes, 1, 1))
        Tv = np.zeros((n_nodes, 3))
        a, s = p.arm_angle, p.leg_spread
        for bone, deg in (("leftUpperArm", a - 90.0), ("rightUpperArm", 90.0 - a),
                          ("leftUpperLeg", s), ("rightUpperLeg", -s)):
            if bone in bones:
                R, piv = _rot_z(deg), joint_pos[bone]
                for k in subtree(bones[bone]):
                    Rm[k], Tv[k] = R, piv - R @ piv
        Vp = np.zeros_like(V)
        for c in range(4):
            Vp += W[:, c:c + 1] * (np.einsum("nij,nj->ni", Rm[Jn[:, c]], V) + Tv[Jn[:, c]])

        # scale to the requested height, feet on the floor, centred
        lo, hi = Vp.min(0), Vp.max(0)
        k = p.height_m / (hi[1] - lo[1])
        Vp = (Vp + np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])) * k
        # hand vertices (mostly skinned to a hand or finger bone): generated views disagree about
        # hands (open in one, a fist in another), so the block builder takes them from the body
        hand_nodes = set()
        for b in ("leftHand", "rightHand"):
            if b in bones:
                hand_nodes |= subtree(bones[b])
        dom = Jn[np.arange(len(Jn)), W.argmax(1)]
        self.hand_mask = np.isin(dom, list(hand_nodes)) if hand_nodes else np.zeros(len(Vp), bool)
        self.hand_points = Vp[self.hand_mask]
        self.surface = trimesh.Trimesh(Vp, F, process=False)
        self.H = p.height_m
        lo, hi = Vp.min(0), Vp.max(0)
        m = 0.05 * self.H
        self.bounds = np.array([lo - m, hi + m]); self.bounds[0, 1] = 0.0
        self.frame = Frame(scale=0.86 * IMG_H / self.H)
        self._build_sdf()

    # ------------------------------------------------------------------ volume
    def grid(self, cell: float, pad: float = 0.0):
        """Voxel grid: occ[iy, ix, iz], iy = 0 at the top, y from 0 upwards, symmetric in x and z
        (even counts, so block edges fall on multiples of `cell`). Returns voxel-centre axes."""
        lo, hi = self.bounds
        xw = max(abs(lo[0]), hi[0]) + pad
        zw = max(abs(lo[2]), hi[2]) + pad
        nx, nz = 2 * int(np.ceil(xw / cell)), 2 * int(np.ceil(zw / cell))
        ny = int(np.ceil((hi[1] + pad) / cell))
        xs = (np.arange(nx) + 0.5 - nx / 2) * cell
        zs = (np.arange(nz) + 0.5 - nz / 2) * cell
        ys = (ny - np.arange(ny) - 0.5) * cell
        return xs, ys, zs

    def _build_sdf(self):
        """Solidify the open, layered surface: surface samples -> voxels -> close -> fill -> SDF."""
        cell = self.H / 280
        xs, ys, zs = self.grid(cell)
        nx, ny, nz = len(xs), len(ys), len(zs)
        n = int(self.surface.area / (cell * cell) * 6)
        pts, _ = trimesh.sample.sample_surface(self.surface, min(max(n, 200000), 3_000_000), seed=0)
        ix = np.clip(np.round((pts[:, 0] - xs[0]) / cell).astype(int), 0, nx - 1)
        iy = np.clip(np.round((ys[0] - pts[:, 1]) / cell).astype(int), 0, ny - 1)
        iz = np.clip(np.round((pts[:, 2] - zs[0]) / cell).astype(int), 0, nz - 1)
        shell = np.zeros((ny, nx, nz), bool)
        shell[iy, ix, iz] = True
        shell = ndi.binary_dilation(shell, iterations=1)          # seal sub-cell gaps between samples
        solid = ndi.binary_fill_holes(ndi.binary_closing(shell, iterations=2))
        solid = ndi.binary_erosion(solid, iterations=1)           # undo the dilation
        lab, cnt = ndi.label(solid)
        if cnt > 1:
            solid = lab == (int(np.argmax(ndi.sum(solid, lab, range(1, cnt + 1)))) + 1)
        sdf = (ndi.distance_transform_edt(~solid) - ndi.distance_transform_edt(solid)) * cell
        self._sdf = sdf.astype(np.float32)
        self._axes = (xs, ys, zs, cell)

    def sdf_grid(self, xs, ys, zs) -> np.ndarray:
        """Signed distance (metres, < 0 inside) on a (len(ys), len(xs), len(zs)) grid."""
        bx, by, bz, cell = self._axes
        X, Y, Z = np.meshgrid((np.asarray(xs) - bx[0]) / cell, (by[0] - np.asarray(ys)) / cell,
                              (np.asarray(zs) - bz[0]) / cell, indexing="xy")
        return ndi.map_coordinates(self._sdf, [Y, X, Z], order=1, mode="constant", cval=1.0).astype(np.float32)

    # ------------------------------------------------------------------ conditioning
    def depth_maps(self, views=VIEW_YAW) -> dict:
        """Orthographic depth (near = bright) for every view, at the generation size."""
        return {v: self.depth_image(VIEW_YAW[v]) for v in views}

    def _inside_points(self):
        if not hasattr(self, "_pts"):
            xs, ys, zs, cell = self._axes
            iy, ix, iz = np.nonzero(self._sdf < 0)
            self._pts = (xs[ix], ys[iy], zs[iz], cell)
        return self._pts

    def _near_grid(self, yaw: float, f: Frame, size):
        """z-buffer of the solid body on a grid of body cells: (near depth toward the camera in
        metres, -inf where empty; cell size in pixels)."""
        x, y, z, cell = self._inside_points()
        u, v, d = f.project(yaw, x, y, z)
        bp = cell * f.scale                                    # body cell in pixels
        W, H = size
        gw, gh = int(np.ceil(W / bp)) + 1, int(np.ceil(H / bp)) + 1
        bu = np.clip((u / bp).astype(int), 0, gw - 1)
        bv = np.clip((v / bp).astype(int), 0, gh - 1)
        near = np.full((gh, gw), -np.inf)
        np.maximum.at(near, (bv, bu), d)
        # a rotated grid leaves pin-holes between splats: fill them from the neighbours
        valid = np.isfinite(near)
        filled = ndi.grey_dilation(np.where(valid, near, -1e9), size=3)
        hole = ~valid & ndi.binary_closing(valid, iterations=1)
        near = np.where(hole, filled, near)
        near[near < -1e8] = -np.inf
        return near, bp

    def near_depth(self, yaw: float, frame: Frame | None = None, size=(IMG_W, IMG_H)) -> np.ndarray:
        """(H, W) metres toward the camera of the body's visible surface; NaN where no body."""
        f = frame or self.frame
        near, bp = self._near_grid(yaw, f, size)
        W, H = size
        valid = np.isfinite(near)
        gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
        coords = [gy / bp - 0.5, gx / bp - 0.5]
        d = ndi.map_coordinates(np.where(valid, near, 0.0), coords, order=1, cval=0.0)
        m = ndi.map_coordinates(valid.astype(np.float32), coords, order=1, cval=0.0)
        return np.where(m > 0.99, d / np.maximum(m, 1e-6), np.nan).astype(np.float32)

    def depth_image(self, yaw: float, frame: Frame | None = None, size=(IMG_W, IMG_H)) -> Image.Image:
        """The body's depth for a camera at `yaw` as a conditioning image (near = bright)."""
        f = frame or self.frame
        near, bp = self._near_grid(yaw, f, size)
        W, H = size
        valid = np.isfinite(near)
        lo, hi = np.percentile(near[valid], [1, 99.5])
        val = np.where(valid, 0.15 + 0.85 * (near - lo) / max(hi - lo, 1e-6), 0.0).astype(np.float32)
        gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
        coords = [gy / bp - 0.5, gx / bp - 0.5]
        img = ndi.map_coordinates(val, coords, order=1, cval=0.0)
        m = ndi.map_coordinates(valid.astype(np.float32), coords, order=1, cval=0.0) > 0.5
        img = np.where(m, ndi.gaussian_filter(img, 1.2), 0.0)
        return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGB")

    def view_width(self, yaw: float) -> float:
        """Width in metres of the body seen from `yaw` (for laying out a multi-view sheet)."""
        V = self.surface.vertices
        a = np.radians(yaw)
        u = V[:, 0] * np.cos(a) - V[:, 2] * np.sin(a)
        return float(2 * np.abs(u).max())

    def mesh(self) -> trimesh.Trimesh:
        m = self.surface.copy()
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=[215, 205, 190, 255])
        return m

    def info(self) -> dict:
        return {"params": asdict(self.p), "title": self.meta.get("title"), "license": self.meta.get("licenseName")}
