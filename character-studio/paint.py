# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Paint the parts of the block model that no input image shows squarely (the sides between the front
and back images), by letting SDXL draw those views *on the model itself*.

For each extra camera (45, 90 and 135 degrees on both sides):
  1. render the current block model from it: colours, depth, and how well each pixel's colour is known
     (the colour confidence of its block: high where the front or back image faces it);
  2. inpaint only the poorly known pixels with SDXL + the depth ControlNet fed the model's own depth,
     so the new strokes follow the model's shape and continue the colours already there;
  3. project the painted image back onto the blocks it shows, and raise their confidence, so the next
     camera continues from it.
Every painted view is drawn on the model's own geometry, so its lines land exactly where the model is
(no ghosting from views drawn separately). The painted images are saved and reused by later builds.

Only 2D models are used (the SDXL pipeline the server already loads)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from blocks import SHADE_SMOOTH, Volume, smooth_normals
from body import IMG_H, IMG_W, Frame

# right side first, then its mirror, from the front round to the back
PAINT_YAWS = (-45.0, 45.0, -90.0, 90.0, -135.0, 135.0)
LOW = 0.35            # colour confidence under which a pixel is repainted
GROW = 6              # px the repaint mask grows into the known area, so seams get redrawn
FEATHER = 3.0         # px soft edge of the mask when the painting is projected back
STRENGTH = 0.6        # how far SDXL may move away from the model's current colours: it redraws lines and
                      # detail but keeps the colour fields (at ~1.0 it invents: bare legs, black tights)
EDGE_PX = 4.0         # colour within this many px of the painted silhouette is not taken (drawn outlines)
TAGS = {45.0: "three-quarter view, facing right",
        90.0: "from side, profile, facing right",
        135.0: "from behind, three-quarter view"}
NEG = {45.0: "", 90.0: "looking at viewer, front view, from behind, ", 135.0: "looking at viewer, face, "}


def surface(vol: Volume):
    occ = vol.occ
    surf = occ & ~ndi.binary_erosion(occ)
    P = vol.idx_to_world(np.argwhere(surf).astype(np.float64))
    N = smooth_normals(occ, max(1.5, 1.5 * SHADE_SMOOTH / vol.s))[surf]
    return surf, P, N


def render_view(vol: Volume, f: Frame, yaw: float, S):
    """-> owner (H, W) surface-block index or -1, zbuf (H, W) metres toward the camera."""
    _, P, _ = S
    u, v, d = f.project(yaw, P[:, 0], P[:, 1], P[:, 2])
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    r = max(1, int(np.ceil(vol.s * f.scale / 2)))                       # each block covers its footprint
    zb = np.full(IMG_H * IMG_W, -np.inf)
    hits = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            uu, vv = ui + dx, vi + dy
            ok = (uu >= 0) & (uu < IMG_W) & (vv >= 0) & (vv < IMG_H)
            k = vv[ok] * IMG_W + uu[ok]
            np.maximum.at(zb, k, d[ok])
            hits.append((k, np.nonzero(ok)[0]))
    owner = np.full(IMG_H * IMG_W, -1, np.int64)
    for k, i in hits:
        win = d[i] >= zb[k]
        owner[k[win]] = i[win]
    return owner.reshape(IMG_H, IMG_W), zb.reshape(IMG_H, IMG_W)


def _depth_image(zb: np.ndarray, valid: np.ndarray) -> Image.Image:
    lo, hi = np.percentile(zb[valid], [1, 99.5])
    val = np.where(valid, 0.15 + 0.85 * (zb - lo) / max(hi - lo, 1e-6), 0.0)
    val = np.where(valid, ndi.gaussian_filter(np.where(valid, val, 0.0), 1.2), 0.0)
    return Image.fromarray((np.clip(val, 0, 1) * 255).astype(np.uint8)).convert("RGB")


def _visible(f: Frame, yaw: float, P, zb, s):
    u, v, d = f.project(yaw, P[:, 0], P[:, 1], P[:, 2])
    ui = np.clip(np.round(u).astype(int), 0, IMG_W - 1)
    vi = np.clip(np.round(v).astype(int), 0, IMG_H - 1)
    return u, v, d >= zb[vi, ui] - 1.5 * s


def apply_view(vol: Volume, f: Frame, yaw: float, img: np.ndarray, mask: np.ndarray, S, conf: np.ndarray):
    """Blend a painted view (H, W, 3) into the colours of the surface blocks it shows, where `mask`
    (H, W, 0..1) says it painted; returns the raised confidence."""
    surf, P, N = S
    _, zb = render_view(vol, f, yaw, S)
    u, v, vis = _visible(f, yaw, P, zb, vol.s)
    a = np.radians(yaw)
    facing = np.maximum(N[:, 0] * np.sin(a) + N[:, 2] * np.cos(a), 0.0)
    m = ndi.map_coordinates(mask.astype(np.float32), [v, u], order=1, mode="constant")
    w = np.where(vis, facing ** 3 * m, 0.0).astype(np.float32)
    hit = w > 1e-3
    if not hit.any():
        return conf
    new = np.stack([ndi.map_coordinates(img[..., c].astype(np.float32), [v[hit], u[hit]], order=1, mode="nearest")
                    for c in range(3)], -1)
    old = vol.colors[surf].astype(np.float32)
    cw = conf[hit][:, None]
    old[hit] = (cw * old[hit] + w[hit, None] * new) / (cw + w[hit, None])
    cols = vol.colors.copy()
    cols[surf] = np.clip(old, 0, 255).astype(np.uint8)
    vol.colors = cols
    conf = conf.copy()
    conf[hit] += w[hit]
    return conf


def _paths(out: Path, yaw: float):
    t = f"{int(yaw):+d}"
    return out / f"paint_{t}.png", out / f"paint_{t}_mask.png"


def paint(pipe, vol: Volume, f: Frame, prompt: str, negative: str, out: Path, seed: int = 1234,
          steps: int = 28, cfg: float = 5.0, control: float = 0.8, strength: float = STRENGTH,
          log=print) -> int:
    """Paint every camera of PAINT_YAWS in turn; the images are saved in `out`. Returns views painted."""
    import torch
    S = surface(vol)
    surf = S[0]
    conf = np.clip(vol.cconf[surf], 0, 1).astype(np.float32) if vol.cconf is not None \
        else np.zeros(int(surf.sum()), np.float32)
    done = 0
    for yaw in PAINT_YAWS:
        owner, zb = render_view(vol, f, yaw, S)
        valid = owner >= 0
        valid = ndi.binary_closing(valid, iterations=2)
        own = np.where(owner >= 0, owner, 0)
        rgb = np.where(valid[..., None], vol.colors[surf][own], 255).astype(np.uint8)
        cmap = np.where(owner >= 0, conf[own], 0.0)
        low = valid & (ndi.grey_closing(cmap, size=3) < LOW)
        low = ndi.binary_opening(low, iterations=1)
        if low.sum() < 400:
            log(f"[paint] {yaw:+.0f}: nothing to paint")
            continue
        mask = ndi.binary_dilation(low, iterations=GROW) & ndi.binary_dilation(valid, iterations=2)
        depth = _depth_image(zb, valid)
        flip = yaw > 0                                                  # draw every view facing right
        im, mk, dp = Image.fromarray(rgb), Image.fromarray((mask * 255).astype(np.uint8)), depth
        if flip:
            im, mk, dp = (x.transpose(Image.FLIP_LEFT_RIGHT) for x in (im, mk, dp))
        key = abs(yaw)
        p = f"{prompt}, full body, standing, a-pose, {TAGS[key]}, simple background, white background, " \
            "masterpiece, high score, great score, absurdres"
        n = NEG[key] + (negative + ", " if negative else "") + \
            "floating hair, wind, multiple views, cast shadow, lowres, bad anatomy, worst quality, low quality, blurry"
        g = torch.Generator("cpu").manual_seed(seed + int(yaw))
        res = pipe(prompt=p, negative_prompt=n, image=im, mask_image=mk, control_image=dp,
                   width=IMG_W, height=IMG_H, strength=strength, num_inference_steps=steps, guidance_scale=cfg,
                   controlnet_conditioning_scale=control, generator=g).images[0]
        if flip:
            res = res.transpose(Image.FLIP_LEFT_RIGHT)
        res = np.asarray(res.convert("RGB"))
        soft = ndi.gaussian_filter(mask.astype(np.float32), FEATHER) * mask
        inside = ndi.distance_transform_edt(valid)                     # anime outlines sit on the edge
        soft = soft * np.clip((inside - EDGE_PX) / EDGE_PX, 0.0, 1.0)
        ip, mp = _paths(out, yaw)
        Image.fromarray(res).save(ip)
        Image.fromarray((soft * 255).astype(np.uint8)).save(mp)
        conf = apply_view(vol, f, yaw, res, soft, S, conf)
        done += 1
        log(f"[paint] {yaw:+.0f}: painted {int(mask.sum())} px")
    _inner(vol, surf)
    return done


def apply_saved(vol: Volume, f: Frame, out: Path) -> int:
    """Reuse the views painted earlier (a rebuild with other settings keeps the painting)."""
    S = surface(vol)
    surf = S[0]
    conf = np.clip(vol.cconf[surf], 0, 1).astype(np.float32) if vol.cconf is not None \
        else np.zeros(int(surf.sum()), np.float32)
    n = 0
    for yaw in PAINT_YAWS:
        ip, mp = _paths(out, yaw)
        if ip.exists() and mp.exists():
            img = np.asarray(Image.open(ip).convert("RGB"))
            mask = np.asarray(Image.open(mp).convert("L")).astype(np.float32) / 255
            conf = apply_view(vol, f, yaw, img, mask, S, conf)
            n += 1
    if n:
        _inner(vol, surf)
    return n


def clear_saved(out: Path):
    for yaw in PAINT_YAWS:
        for p in _paths(out, yaw):
            p.unlink(missing_ok=True)


def _inner(vol: Volume, surf):
    from scipy.spatial import cKDTree
    inner = vol.occ & ~surf
    if inner.any():
        _, nn = cKDTree(np.argwhere(surf)).query(np.argwhere(inner))
        vol.colors[inner] = vol.colors[surf][nn]
