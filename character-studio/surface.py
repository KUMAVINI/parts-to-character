# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Depth surfaces from normal maps (the ECON idea, written for this project).

A normal map holds the slope of the surface at every pixel. Integrating the slopes gives the
surface itself, with the folds, hair strands and bows that a monocular depth map flattens. Slopes
alone leave the overall depth free, so a weak pull toward the calibrated depth map pins the large
scale, and the solve never lets a surface sink into the reference body.

Least squares over the foreground pixels:
    sum_edges  w_e (z_j - z_i - g_e)^2  +  lam * sum_pixels (z_i - prior_i)^2
g_e is the slope the normals give along the edge. An edge across a depth jump (hair in front of a
shoulder, an arm in front of the body) must not be integrated across: its weight drops where the
depth map jumps, and again (iteratively reweighted) where the solution cannot follow the slopes.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def _down(a: np.ndarray, k: int) -> np.ndarray:
    if k == 1:
        return a
    H, W = a.shape[:2]
    H2, W2 = H // k, W // k
    a = a[:H2 * k, :W2 * k]
    return a.reshape(H2, k, W2, k, *a.shape[2:]).mean((1, 3))


def integrate(normals: np.ndarray, mask: np.ndarray, prior: np.ndarray, px_m: float,
              floor: np.ndarray | None = None, lam: float = 2e-3, jump: float = 0.02,
              iters: int = 3, step: int = 2):
    """normals (H, W, 3) in the camera frame (x right, y up, z toward the camera), mask (H, W),
    prior (H, W) metres toward the camera (finite where mask), px_m metres per pixel.
    floor: the body's surface (metres, NaN = none); the result never goes behind it.
    Works on a grid `step` times coarser; returns (z at full size, NaN outside the mask)."""
    H, W = mask.shape
    n = _down(normals.astype(np.float64), step)
    m = _down(mask.astype(np.float64), step) > 0.5
    m = ndi.binary_erosion(m, iterations=1)                       # silhouette-edge normals are unreliable
    pr = _down(np.where(mask, prior, 0.0), step) / np.maximum(_down(mask.astype(np.float64), step), 1e-6)
    h = px_m * step
    nz = np.maximum(n[..., 2], 0.2)                               # caps the slope at about 5:1
    zu = -n[..., 0] / nz * h                                      # dz per pixel to the right
    zv = n[..., 1] / nz * h                                       # dz per pixel down (y is up)

    idx = -np.ones(m.shape, np.int64)
    N = int(m.sum())
    idx[m] = np.arange(N)
    rows_i, rows_j, g = [], [], []
    for (a, b, s) in (((slice(None), slice(None, -1)), (slice(None), slice(1, None)), zu),
                      ((slice(None, -1), slice(None)), (slice(1, None), slice(None)), zv)):
        e = m[a] & m[b]
        rows_i.append(idx[a][e]); rows_j.append(idx[b][e])
        g.append(0.5 * (s[a][e] + s[b][e]))
    I, J, G = np.concatenate(rows_i), np.concatenate(rows_j), np.concatenate(g)
    P = pr[m]
    w = np.ones(len(I))
    w[np.abs(P[J] - P[I]) > jump] = 0.02                          # depth jump: do not integrate across
    E = len(I)
    D = sp.csr_matrix((np.r_[-np.ones(E), np.ones(E)], (np.r_[np.arange(E), np.arange(E)], np.r_[I, J])),
                      shape=(E, N))
    L = sp.identity(N, format="csr") * lam
    z = P.copy()
    for it in range(iters):
        Wd = sp.diags(w)
        A = (D.T @ Wd @ D + L).tocsc()
        z = spsolve(A, D.T @ (w * G) + lam * P)
        r = np.abs(D @ z - G)
        sigma = max(3 * np.median(r), h * 0.5)
        w = np.where(np.abs(P[J] - P[I]) > jump, 0.02, 1.0) / (1.0 + (r / sigma) ** 2)

    out = np.full(m.shape, np.nan)
    out[m] = z
    # back to full size: fill the eroded rim from the inside, then bilinear
    filled = out.copy()
    hole = np.isnan(filled)
    if (~hole).any():
        _, (iy, ix) = ndi.distance_transform_edt(hole, return_indices=True)
        filled = filled[iy, ix]
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    full = ndi.map_coordinates(filled, [(gy + 0.5) / step - 0.5, (gx + 0.5) / step - 0.5], order=1, mode="nearest")
    if floor is not None:
        full = np.where(np.isfinite(floor), np.maximum(full, floor - 0.004), full)
    return np.where(mask, full, np.nan).astype(np.float32)
