# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Block (voxel) builder: character images from up to five directions -> a model of coloured cubes.

All images were generated on the reference body's own orthographic cameras (or aligned onto them),
so every block projects to a known pixel area in every view (see body.VIEW_YAW).

Each view rules out the blocks outside its silhouette or in front of its depth surface (monocular
depth calibrated to metres against the body's own depth). The front view always decides; the other
views vote, and with four or more of them a block goes only when two agree, so one inconsistent
generated view cannot cut away hair. Further:
  * blocks stay within `max_offset` metres of the body (keeps the arm-torso gaps open);
  * depth does not carve within `depth_free` of the body (it cannot tell hair on the back from the
    back), and the layer the front image shows is protected from the other views' votes;
  * thin sheets get a minimum thickness, then the occupancy is smoothed in 3D so the stacked layers
    follow one surface instead of stepping a block in and out row by row.
Blocks deep inside the body are always kept, so the figure never comes out hollow.

Colour: every view that sees a block contributes, weighted by how squarely it faces the surface,
so there are no seams where one view hands over to the next. The GLB carries the smoothed shape's
normals so light falls on the cubes as on one continuous surface from any angle.

Index space: occ[iy, ix, iz], iy = 0 at the top. World (metres, Y-up, facing +Z):
  x = (ix + 0.5 - cx) * s,   y = (H - iy - 0.5) * s,   z = (iz + 0.5 - cz) * s
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.ndimage as ndi
import trimesh
from PIL import Image
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

from body import IMG_H, IMG_W, VIEW_YAW, Body, Frame


SIDE_WEIGHT = 0.35                # a side image's weight against the front / back images (colour)
SHADE_SMOOTH = 0.008              # m: the light follows the shape smoothed over this length, not each block step
EDGE_SMOOTH = 0.004               # m: the front outline is smoothed over this length
SURF_SMOOTH = 0.012               # m: front / back surfaces are smoothed over this length
REF_BLOCK = 1.6 / 192             # m: the block size `smooth` was tuned at
SEEN_TOL = 0.02                   # m: a side image's colour goes only onto blocks this close to what it shows
DETAIL_SIGMA = 5.0                # px: what counts as a fine line in an image
DETAIL_OWN = 0.6                  # a view's weight share above which its fine lines show
MAX_RES = 640                    # blocks tall; past ~1 block per image pixel nothing is gained


@dataclass
class BlockParams:
    resolution: int = 512          # blocks from the feet to the top of the head (many small blocks)
    palette: int = 0               # number of block colours (0 = keep every colour)
    max_offset: float = 0.12       # metres clothes / hair may extend from the body
    coverage: float = 0.4          # fraction of a block's pixel area that must be inside the silhouette
    use_depth: bool = True
    use_side: bool = False
    back_silhouette: bool = False  # also intersect with the back silhouette (can cut hair)
    smooth: float = 0.6           # shape smoothing radius in blocks (removes row-by-row ledges; 0 = off)
    min_thickness: float = 0.04    # metres: thinner parts (hair sheets) are thickened backwards
    use_normals: bool = True       # build from normal-integrated front / back surfaces when available
    cloth: float = 0.015           # metres clothes may add on the body where no view shows more
    depth_free: float = 0.02    # metres from the body inside which depth maps do not carve
    use_body: bool = True          # use the reference human body (off: any character, from the images alone)
    round: bool = True             # round every part's cross-section by its own width (silhouette inflation)
    height_m: float = 1.6          # model height without a body
    # local thickness edits: [{"box": [x0, y0, x1, y1] (0..1000 of the front image), "depth": scale}, ...]
    regions: list = field(default_factory=list)
    side_color: bool = False       # also colour from side images (they draw eyes and strands elsewhere: ghosts)


class Volume:
    def __init__(self, occ, colors, s, cx, cz):
        self.occ = occ              # (H, W, D) bool
        self.colors = colors        # (H, W, D, 3) uint8, valid where occ
        self.s, self.cx, self.cz = s, cx, cz
        self.nmap = None            # (H, W, D, 3) image normals * confidence on surface blocks (or None)
        self.nconf = None           # (H, W, D) that confidence, 0..1
        self.cconf = None           # (H, W, D) how squarely an input image saw each surface block's colour

    @property
    def shape(self):
        return self.occ.shape

    def idx_to_world(self, p):
        H = self.occ.shape[0]
        return np.stack([(p[..., 1] + 0.5 - self.cx) * self.s, (H - p[..., 0] - 0.5) * self.s,
                         (p[..., 2] + 0.5 - self.cz) * self.s], -1)


def _sample(img: np.ndarray, u, v, order=1):
    return ndi.map_coordinates(img, [v, u], order=order, mode="constant", cval=0.0)


def _fit_depth(d: np.ndarray, target: np.ndarray, w: np.ndarray):
    """Robust least squares target = a*d + b on the pixels where w is true (drop the worst 30% once)."""
    x, y = d[w].astype(np.float64), target[w].astype(np.float64)
    if len(x) < 30 or x.std() < 1e-6:
        return None
    A = np.stack([x, np.ones_like(x)], 1)
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    r = np.abs(A @ sol - y)
    keep = r <= np.percentile(r, 70)
    sol = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
    corr = np.corrcoef(A[keep] @ sol, y[keep])[0, 1] if keep.sum() > 2 else 0
    return sol if np.isfinite(corr) and corr > 0.3 else None


def _normal_filtered(normal: np.ndarray, rgba: np.ndarray, block_px: float) -> np.ndarray:
    """The view's normal map box-filtered to the block size with the same weights as the colour
    (divide by _area_filtered's `den` after sampling)."""
    a = rgba[..., 3] > 127
    w = ndi.binary_erosion(a, iterations=2).astype(np.float32)
    w = np.where(w.sum() > 0, w, a.astype(np.float32))
    k = max(1, int(round(block_px)))
    return np.stack([ndi.uniform_filter(normal[..., c].astype(np.float32) * w, k) for c in range(3)], -1)


def _normal_filters(views: dict, names: list, block_px: float) -> dict:
    return {v: _normal_filtered(views[v]["normal"], views[v]["rgba"], block_px)
            for v in names if views[v].get("normal") is not None}


def _area_filtered(rgba: np.ndarray, block_px: float):
    """Box-filter each view to the block size: (alpha coverage, alpha-weighted colour) images.
    The silhouette edge is eroded a little for colour so background fringes do not tint the blocks."""
    a = (rgba[..., 3] > 127).astype(np.float32)
    k = max(1, int(round(block_px)))
    cov = ndi.uniform_filter(a, k)
    w = ndi.binary_erosion(a > 0, iterations=2).astype(np.float32)
    w = np.where(w.sum() > 0, w, a)
    rgb = rgba[..., :3].astype(np.float32)
    num = np.stack([ndi.uniform_filter(rgb[..., c] * w, k) for c in range(3)], -1)
    den = ndi.uniform_filter(w, k)
    return cov, num, den


def _bins(u, v, bp: float):
    """Pixel position -> bin of one block's size (for z-buffers)."""
    bu = np.clip((u / bp).astype(np.int64), 0, int(IMG_W / bp) + 1)
    bv = np.clip((v / bp).astype(np.int64), 0, int(IMG_H / bp) + 1)
    return bv * (int(IMG_W / bp) + 2) + bu


def _front_most(key: np.ndarray, d: np.ndarray, n_bins: int) -> np.ndarray:
    """For each element, the largest depth (nearest to the camera) among the elements in its bin."""
    zb = np.full(n_bins, -np.inf)
    np.maximum.at(zb, key, d)
    return zb[key]


def build_blocks(body: Body, views: dict, p: BlockParams | None = None):
    """views: {view name (see body.VIEW_YAW): {'rgba': HxWx4 uint8, 'depth': HxW float}}, all on
    the body's frame. Any subset works as long as it has the front."""
    p = p or BlockParams()
    if "front" not in views:
        raise ValueError("A front image is required.")
    if body is None or not p.use_body or p.round or (p.use_normals and views["front"].get("normal") is not None):
        return build_from_surfaces(body, views, p)
    f = body.frame
    s = body.H / max(16, min(MAX_RES, p.resolution))
    bp = s * f.scale                                                    # one block in pixels
    n_bins = (int(IMG_H / bp) + 2) * (int(IMG_W / bp) + 2)
    xs, ys, zs = body.grid(s, pad=p.max_offset + 2 * s)
    dist = body.sdf_grid(xs, ys, zs)                                    # (ny, nx, nz) metres
    ny, nx, nz = dist.shape
    names = [v for v in VIEW_YAW if v in views and (v != "side" or p.use_side)]
    X = np.broadcast_to(xs[None, :, None], dist.shape).astype(np.float32)
    Z = np.broadcast_to(zs[None, None, :], dist.shape).astype(np.float32)
    Vimg = np.broadcast_to((f.foot_v - ys * f.scale)[:, None, None], dist.shape).astype(np.float32)
    body_in = dist < 0
    tol = max(0.015, s)

    # Every view votes against the blocks it can rule out: outside its silhouette, or in front of
    # its (calibrated) depth surface. The front image always decides; of the others, one view alone
    # may be wrong (a generated back view with shorter hair), so with four or more other views a
    # block goes only when two of them reject it.
    others = [v for v in names if v != "front"]
    need = 2 if len(others) >= 3 else 1
    rejects = np.zeros(dist.shape, np.uint8)
    filt, report = {}, {}
    front_in = protect = None
    for v in names:
        yaw = VIEW_YAW[v]
        a = np.radians(yaw)
        U = (f.cx + (X * np.cos(a) - Z * np.sin(a)) * f.scale).astype(np.float32)
        D = (X * np.sin(a) + Z * np.cos(a)).astype(np.float32)
        filt[v] = _area_filtered(views[v]["rgba"], bp)
        inside = _sample(filt[v][0], U, Vimg) >= p.coverage
        if v == "front":
            front_in = inside
        # in the three-view mode the back silhouette is off by default (it used to cut long hair)
        sil_votes = not (v == "back" and need == 1 and not p.back_silhouette)
        rej = ~inside if sil_votes else np.zeros_like(inside)
        dep = views[v].get("depth")
        if p.use_depth and dep is not None:
            dimg = ndi.gaussian_filter(dep.astype(np.float32), max(1.0, 0.5 * bp))
            dval = _sample(dimg, U, Vimg)
            # calibrate on the body blocks this camera sees: their depth is known in metres
            key = _bins(U[body_in], Vimg[body_in], bp)
            Db = D[body_in]
            seen = (Db >= _front_most(key, Db, n_bins) - 0.75 * s) & inside[body_in]
            sol = _fit_depth(dval[body_in], Db, seen)
            if sol is None or sol[0] <= 0:                              # disparity grows toward the camera
                report[v] = "depth fit rejected"
            else:
                report[v] = f"a={sol[0]:.4g} b={sol[1]:.4g}"
                # Monocular depth cannot tell hair lying on the back from the back itself, so
                # close to the body it would carve the hair away; there the silhouettes decide.
                surf = sol[0] * dval + sol[1]
                rej |= inside & (D > surf + tol) & (dist > p.depth_free)
                if v == "front":
                    # the layer the front image shows is the one thing every viewer looks at:
                    # other views (drawn separately, they can leave out hair between the arm and
                    # the body) may not vote it away
                    protect = inside & (D <= surf + tol) & (D >= surf - p.min_thickness)
                del surf
            del dval
        if v == "front":
            occ = ~rej
        else:
            rejects += rej
        del U, D, rej
    occ &= rejects < need
    if protect is not None:
        occ |= protect
    occ &= dist < p.max_offset
    hull = front_in

    # Where depth surfaces nearly meet (hair hanging beside the body) the carving can leave a
    # sheet one or two blocks thick: paper-thin from the side and streaky at 45 degrees. Give every
    # front column a minimum thickness, grown backwards from its front surface.
    iz = np.arange(nz)[None, None, :]
    T = max(3, int(round(p.min_thickness / s)))
    has = occ.any(2)
    zf = np.where(has, nz - 1 - np.argmax(occ[:, :, ::-1], axis=2), -1)
    thin = has & (occ.sum(2) < T)
    occ |= thin[:, :, None] & (iz <= zf[:, :, None]) & (iz > zf[:, :, None] - T) & hull & (dist < p.max_offset)
    if p.smooth > 0:
        # Each image row is carved on its own, so neighbouring layers disagree by a block or two and
        # the surface gets ledges that show at oblique angles. Smoothing the occupancy in 3D and
        # thresholding it again keeps the cubes but makes the stacked surface follow one shape.
        before = occ
        occ = ndi.gaussian_filter(occ.astype(np.float32), p.smooth) > 0.5
        # never lose what the front image shows: columns emptied by the smoothing get their front
        # surface back
        lost = before.any(2) & ~occ.any(2)
        occ |= lost[:, :, None] & before & (iz > zf[:, :, None] - T)
    occ |= hull & (dist < -0.5 * s)                                     # never lose the body core
    occ = _body_hands(occ, body, xs, ys, zs, dist, s)
    lab, n = ndi.label(occ)
    if n == 0:
        raise ValueError("No blocks survived. Check that the images show the whole character.")
    if n > 1:
        occ = lab == (int(np.argmax(ndi.sum(occ, lab, range(1, n + 1)))) + 1)
    occ = ndi.binary_fill_holes(occ)

    vol = Volume(occ, np.zeros(occ.shape + (3,), np.uint8), s, cx=nx / 2.0, cz=nz / 2.0)
    _color_blocks(vol, f, filt, names, _normal_filters(views, names, bp))
    used = quantize(vol, p.palette)
    stats = {"blocks": int(occ.sum()), "surface_blocks": int((occ & ~ndi.binary_erosion(occ)).sum()),
             "grid": [nx, ny, nz], "block_m": round(s, 4), "colors": used, "views": names,
             "votes_to_remove": need, "depth_fit": report, "params": asdict(p)}
    return vol, stats


def view_surface(view: dict, frame: Frame, target: np.ndarray, floor: np.ndarray | None = None
                 ) -> tuple[np.ndarray, str]:
    """Integrate one view's normal map into a depth surface (metres toward that camera, NaN off the
    character). The monocular depth, fitted to metres on `target` (the body's own depth, or a guess
    from the silhouettes), sets the large scale; `floor` (the body) is never gone behind."""
    from surface import integrate
    mask = view["rgba"][..., 3] > 127
    seen = mask & np.isfinite(target)
    prior, note = None, "no depth fit: silhouette guess"
    if view.get("depth") is not None:
        d = ndi.gaussian_filter(view["depth"].astype(np.float32), 2.0)
        sol = _fit_depth(d, np.where(seen, target, 0), seen)
        if sol is not None and sol[0] > 0:
            prior, note = sol[0] * d + sol[1], f"depth fit a={sol[0]:.4g} b={sol[1]:.4g}"
    if prior is None:                                                   # the target, its edge beyond it
        fl = np.where(seen, target, np.nan)
        if not seen.any():
            fl = np.zeros_like(target, dtype=np.float64)
        _, (iy, ix) = ndi.distance_transform_edt(np.isnan(fl), return_indices=True)
        prior = fl[iy, ix]
    z = integrate(view["normal"], mask, prior, 1.0 / frame.scale, floor=floor)
    return z, note


# ------------------------------------------------------------------ silhouette inflation
def inflate(mask: np.ndarray, unit: float = 1.0):
    """Round every part of a silhouette by its own width (the Teddy / Monster Mash idea).
    Each pixel takes the half-width R of the nearest point of the silhouette's medial ridge and its
    own distance e from the outline; a round cross-section of radius R is sqrt(R^2 - (R - e)^2)
    thick there. Arms, tails, ears, legs and handles come out as tubes, wide parts as thick bodies,
    without knowing what any of them is. Returns (half thickness, profile 0..1), both 0 outside;
    `unit` converts pixels to metres. Also returns the nearest ridge pixel's indices (iy, ix)."""
    m = ndi.binary_opening(mask, iterations=1)                          # outline noise makes false ridges
    m = m if m.any() else mask
    d = ndi.distance_transform_edt(m)
    ridge = m & (d >= ndi.maximum_filter(d, size=3)) & (d >= 1.5)
    if not ridge.any():
        ridge = m & (d >= d.max())
    _, (iy, ix) = ndi.distance_transform_edt(~ridge, return_indices=True)
    R = d[iy, ix]
    e = np.clip(d - 0.5, 0, None)
    prof = np.sqrt(np.clip(1.0 - (1.0 - np.minimum(e / np.maximum(R, 1e-6), 1.0)) ** 2, 0, 1))
    prof = np.where(mask, np.maximum(prof, 0.3 * mask), 0.0)
    return (R * prof * unit).astype(np.float32), prof.astype(np.float32), (iy, ix)


def _frame_from_views(views: dict, height_m: float) -> Frame:
    """Without a body: the front silhouette spans `height_m` from its lowest row up."""
    a = views["front"]["rgba"][..., 3] > 127
    rows = np.nonzero(a.any(1))[0]
    if not len(rows):
        raise ValueError("The front image is empty.")
    return Frame(scale=(rows[-1] + 1 - rows[0]) / height_m, cx=a.shape[1] / 2, foot_v=float(rows[-1] + 1))


def _grid_from_views(views: dict, f: Frame, s: float, pad: float):
    """Grid like Body.grid, sized from the silhouettes (front/back give x, side gives z)."""
    def span(v, yaw):
        a = views[v]["rgba"][..., 3] > 127
        cols = np.nonzero(a.any(0))[0]
        rows = np.nonzero(a.any(1))[0]
        w = max(abs(cols[0] - f.cx), abs(cols[-1] + 1 - f.cx)) / f.scale
        return w, (f.foot_v - rows[0]) / f.scale
    xw, top = span("front", 0.0)
    zw = xw
    if "side" in views:
        zw, t2 = span("side", -90.0)
        top = max(top, t2)
    xw, zw = xw + pad, zw + pad
    nx, nz = 2 * int(np.ceil(xw / s)), 2 * int(np.ceil(zw / s))
    ny = int(np.ceil((top + pad) / s))
    return ((np.arange(nx) + 0.5 - nx / 2) * s, (ny - np.arange(ny) - 0.5) * s,
            (np.arange(nz) + 0.5 - nz / 2) * s)


def _side_rows(views: dict, f: Frame, H: int) -> np.ndarray:
    """Per image row, the middle (world z) of the side silhouette; 0 where there is none."""
    c = np.zeros(H, np.float32)
    if "side" not in views:
        return c
    a = views["side"]["rgba"][..., 3] > 127
    for v in range(min(H, a.shape[0])):
        u = np.nonzero(a[v])[0]
        if len(u):
            c[v] = ((u[0] + u[-1] + 1) / 2 - f.cx) / f.scale       # side camera: image-right = +z
    has = np.array([a[v].any() for v in range(min(H, a.shape[0]))] + [False] * max(0, H - a.shape[0]))
    if has.any() and not has.all():
        idx = np.nonzero(has)[0]
        c = np.interp(np.arange(H), idx, c[idx]).astype(np.float32)
    return c


def _fill_silhouette(occ: np.ndarray, inside: np.ndarray, reach: int = 8) -> np.ndarray:
    """The side view shows where the character is; wherever its silhouette has no block behind it
    (hair hanging at the back, a muzzle, a too-thin guess), copy in the nearest covered slice of the
    same height, so the model fills every view's outline. Only for the side view (yaw -90), whose
    lines of sight run along x: occ[iy, :, iz]."""
    want = inside.any(1)                                                # (ny, nz): the side silhouette
    have = occ.any(1)
    miss = want & ~have
    if not miss.any() or not have.any():
        return occ
    d, (jy, jz) = ndi.distance_transform_edt(~have, sampling=(1e6, 1.0), return_indices=True)  # same height
    iy, iz = np.nonzero(miss & (d <= reach))
    out = occ.copy()
    out[iy, :, iz] = occ[jy[iy, iz], :, jz[iy, iz]] & inside[iy, :, iz]
    return out


def _region_depth(regions: list, uf, vf, shape, zf, zb):
    """Scale the thickness (about each column's middle) inside boxes drawn on the front image, with a
    soft edge so no step shows. Boxes are in 0..1000 of the image's width and height, the way a vision
    model points at things; nothing here knows what the boxed part is."""
    Hi, Wi = shape
    k = np.ones_like(zf)
    for r in regions:
        try:
            x0, y0, x1, y1 = [float(t) for t in r["box"]]
            sc = float(r["depth"])
        except (KeyError, TypeError, ValueError):
            continue
        inside = ((uf >= x0 / 1000 * Wi) & (uf <= x1 / 1000 * Wi) &
                  (vf >= y0 / 1000 * Hi) & (vf <= y1 / 1000 * Hi)).astype(np.float32)
        w = np.clip(ndi.gaussian_filter(inside, 2.0) * 1.5, 0, 1) if inside.any() else inside
        k *= 1.0 + w * (np.clip(sc, 0.5, 1.6) - 1.0)
    c, h = 0.5 * (zf + zb), 0.5 * (zf - zb)
    return c + h * k, c - h * k


def _smooth_cols(z: np.ndarray, col: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-smooth a per-column surface over the columns in `col` only (normalized convolution),
    so the outline does not pull it toward the empty outside."""
    if sigma < 0.3:
        return z
    w = col.astype(np.float32)
    num = ndi.gaussian_filter(np.where(col, z, 0.0).astype(np.float32), sigma)
    den = ndi.gaussian_filter(w, sigma)
    return np.where(col & (den > 1e-3), num / np.maximum(den, 1e-6), z)


def _round_columns(col: np.ndarray, zf: np.ndarray, zb: np.ndarray, s: float):
    """Make every part round across its width, seen from the front: filling all of the space
    between a front and a back surface gives slab-like parts with square sides (arms like eraser
    stamps, a boxy torso). Each column keeps at most the thickness a round (elliptical) cross-
    section of its part would have there, scaled by the part's measured thickness at its middle."""
    _, prof, (iy, ix) = inflate(col)
    # A part ending in a horizontal edge (a skirt hem, a sleeve) is round across, not upwards from
    # that edge: never thinner than its own row run would make it.
    e = ndi.distance_transform_edt(col, sampling=(1e6, 1.0))           # distance along the row only
    runs, n = ndi.label(col, structure=[[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    T = np.where(col, zf - zb, 0.0)
    cap = T[iy, ix] * prof                                              # thickness at the part's middle
    if n:
        lab = np.arange(1, n + 1)
        pick = np.maximum(runs - 1, 0)
        Rr = np.asarray(ndi.maximum(e, runs, lab))[pick]
        Trun = np.asarray(ndi.maximum(T, runs, lab))[pick]
        ph = np.sqrt(np.clip(1.0 - (1.0 - np.minimum((e - 0.5) / np.maximum(Rr, 1e-6), 1.0)) ** 2, 0, 1))
        cap = np.maximum(cap, np.where(col, Trun * ph, 0.0))
    h = 0.5 * np.maximum(np.minimum(T, cap), s)
    c = 0.5 * (zf + zb)
    return c + h, c - h


def _hand_zone(body: Body, xs, ys, zs, reach: float = 0.015) -> np.ndarray | None:
    """Blocks nearer to the body's hands than to the rest of it (and within `reach` of them)."""
    hp = getattr(body, "hand_points", None)
    if hp is None or not len(hp):
        return None
    V = body.surface.vertices
    is_hand = body.hand_mask
    # the VRM repeats vertices along seams; a copy owned by another bone at the same spot is not "other"
    other = V[~is_hand]
    dup = cKDTree(hp).query(other)[0] < 1e-6
    other = other[~dup]
    lo, hi = hp.min(0) - reach, hp.max(0) + reach
    ix = np.nonzero((xs >= lo[0]) & (xs <= hi[0]))[0]
    iy = np.nonzero((ys >= lo[1]) & (ys <= hi[1]))[0]
    iz = np.nonzero((zs >= lo[2]) & (zs <= hi[2]))[0]
    zone = np.zeros((len(ys), len(xs), len(zs)), bool)
    if not (len(ix) and len(iy) and len(iz)):
        return zone
    Gy, Gx, Gz = np.meshgrid(iy, ix, iz, indexing="ij")
    P = np.stack([xs[Gx], ys[Gy], zs[Gz]], -1).reshape(-1, 3)
    dh, _ = cKDTree(hp).query(P)
    do, _ = cKDTree(other).query(P)
    zone[Gy.ravel(), Gx.ravel(), Gz.ravel()] = (dh < reach) & (dh < do)
    return zone


def _body_hands(occ: np.ndarray, body: Body, xs, ys, zs, dist: np.ndarray, s: float) -> np.ndarray:
    """Replace the hands with the body's own hands (images disagree: open in one view, a fist in
    another, which shows as hands opening and closing while the model turns)."""
    zone = _hand_zone(body, xs, ys, zs)
    if zone is None:
        return occ
    occ = occ & ~zone
    return occ | (zone & (dist < 0.5 * s))


def _allowed_offset(body: Body, views: dict, names: list, xs, ys, zs) -> np.ndarray:
    """How far (metres) blocks may stand off the body, from how far each view's silhouette sticks
    out past the body's own silhouette there, taking the largest over the views.
    Filling everything between a front and a back surface turns an arm into a flat slab with
    square edges (an eraser stamp): its outline matches the body's arm in every view, so here it
    only gets the clothing margin and keeps the body's round cross-section. Hair, skirts and bows
    stick out in at least one view and get that much room."""
    f = body.frame
    shape = (len(ys), len(xs), len(zs))
    X = np.broadcast_to(xs[None, :, None], shape).astype(np.float32)
    Y = np.broadcast_to(ys[:, None, None], shape).astype(np.float32)
    Z = np.broadcast_to(zs[None, None, :], shape).astype(np.float32)
    out = np.zeros(shape, np.float32)
    for v in names:
        yaw = VIEW_YAW[v]
        body_sil = np.isfinite(body.near_depth(yaw))
        excess = ndi.distance_transform_edt(~body_sil).astype(np.float32) / f.scale
        excess[views[v]["rgba"][..., 3] <= 127] = 0.0
        U, Vv, _ = f.project(yaw, X, Y, Z)
        np.maximum(out, _sample(excess, U.astype(np.float32), Vv.astype(np.float32)), out=out)
    return out


def build_from_surfaces(body: Body | None, views: dict, p: BlockParams):
    """Front and back surfaces integrated from normal maps (or, without them, the silhouettes
    inflated); the blocks between them are filled, then every part is rounded across its own width
    (`round`), so arms are tubes and a torso is an ellipse rather than a slab. The side views trim
    what is outside them, and colour comes from every view as in build_blocks.

    With a reference body (`use_body`) the body calibrates the depth maps, keeps the figure from
    going hollow and supplies the hands. Without one, nothing here assumes a human: the camera
    frame and the grid come from the silhouettes, so animals, mascots and props work the same way."""
    use_body = body is not None and p.use_body
    f = body.frame if use_body else _frame_from_views(views, p.height_m)
    H = body.H if use_body else p.height_m
    s = H / max(16, min(MAX_RES, p.resolution))
    bp = s * f.scale
    if use_body:
        xs, ys, zs = body.grid(s, pad=p.max_offset + 2 * s)
        dist = body.sdf_grid(xs, ys, zs)
    else:
        xs, ys, zs = _grid_from_views(views, f, s, pad=2 * s)
        dist = None
    ny, nx, nz = len(ys), len(xs), len(zs)
    names = [v for v in VIEW_YAW if v in views and (v != "side" or p.use_side)]
    filt = {v: _area_filtered(views[v]["rgba"], bp) for v in names}
    report = {}
    zc_row = _side_rows(views if p.use_side else {}, f, views["front"]["rgba"].shape[0])

    def guess(view, sign):
        """Depth toward the camera without a body: the side view's middle plus the inflated
        silhouette (round parts around the middle of the character)."""
        m = view["rgba"][..., 3] > 127
        h, _, _ = inflate(m, 1.0 / f.scale)
        return np.where(m, sign * zc_row[:m.shape[0], None] + h, np.nan)

    Yc, Xc = np.meshgrid(ys, xs, indexing="ij")                         # (ny, nx) block columns
    uf, vf = f.front(Xc, Yc)
    cov_f = _sample(filt["front"][0], uf, vf)
    # a patterned edge (fishnet, lace, fur) makes the outline jag row by row, which shows as rings
    # once the blocks are small: smooth the outline over a few millimetres first
    cov_f = ndi.gaussian_filter(cov_f, max(0.0, EDGE_SMOOTH / s))
    col = cov_f >= p.coverage
    fv = views["front"]
    if fv.get("normal") is not None and p.use_normals:
        target = body.near_depth(0.0) if use_body else guess(fv, 1.0)
        zf_img, report["front"] = view_surface(fv, f, target, body.near_depth(0.0) if use_body else None)
    else:
        zf_img, report["front"] = guess(fv, 1.0), "silhouette inflation"
    zf = _sample(np.nan_to_num(zf_img, nan=-9.0), uf, vf, order=0)
    col &= zf > -5

    # back surface, as world z; fall back to the body's back, then to the mirrored front
    ub, vb = f.back(Xc, Yc)
    zb = np.full(Xc.shape, np.nan)
    if "back" in views:
        bv = views["back"]
        if bv.get("normal") is not None and p.use_normals:
            target = body.near_depth(180.0) if use_body else guess(bv, -1.0)
            zb_img, report["back"] = view_surface(bv, f, target, body.near_depth(180.0) if use_body else None)
        else:
            zb_img, report["back"] = guess(bv, -1.0), "silhouette inflation"
        cov_b = _sample(filt["back"][0], ub, vb)
        zbs = _sample(np.nan_to_num(zb_img, nan=9.0), ub, vb, order=0)
        zb = np.where((cov_b >= p.coverage) & (zbs < 5), -zbs, np.nan)
    if use_body:
        bb = -_sample(np.nan_to_num(body.near_depth(180.0), nan=9.0), ub, vb, order=0)
        zb = np.where(np.isnan(zb) & (bb > -5), bb, zb)
    zc_col = np.interp(vf[:, 0], np.arange(len(zc_row)), zc_row)[:, None]
    zb = np.where(np.isnan(zb), 2 * zc_col - zf, zb)                    # mirror the front about the middle
    zb = np.minimum(zb, zf - p.min_thickness)

    if p.round:
        zf, zb = _round_columns(col, zf, zb, s)
    # Every image row is integrated and rounded on its own, so neighbouring rows disagree a little
    # and the surface shows as stacked rings once the blocks are small. Smooth the two surfaces over
    # a fixed length (SURF_SMOOTH metres) inside the outline, whatever the block size.
    zf, zb = _smooth_cols(zf, col, SURF_SMOOTH / s), _smooth_cols(zb, col, SURF_SMOOTH / s)
    if p.regions:
        zf, zb = _region_depth(p.regions, uf, vf, fv["rgba"].shape[:2], zf, zb)

    Z = zs[None, None, :]
    occ = col[:, :, None] & (Z <= zf[:, :, None] + 0.5 * s) & (Z >= zb[:, :, None] - 0.5 * s)

    # side views trim what is outside them (with a body, not within depth_free of it)
    shape = (ny, nx, nz)
    for v in names:
        if v in ("front", "back"):
            continue
        U, Vv, _ = f.project(VIEW_YAW[v], np.broadcast_to(xs[None, :, None], shape),
                             np.broadcast_to(ys[:, None, None], shape), np.broadcast_to(zs[None, None, :], shape))
        cov_v = ndi.gaussian_filter(filt[v][0], EDGE_SMOOTH * f.scale)   # patterned edges: see the front
        inside = _sample(cov_v, U.astype(np.float32), Vv.astype(np.float32)) >= p.coverage
        occ &= (inside | (dist < p.depth_free)) if use_body else inside
        if v == "side":
            occ = _fill_silhouette(occ, inside)
    if use_body:
        occ &= dist < np.minimum(p.max_offset, p.cloth + _allowed_offset(body, views, names, xs, ys, zs))
        occ |= col[:, :, None] & (dist < -0.5 * s)
    # without a body nothing steadies the guessed back and the side fill, which leaves row-by-row
    # stripes: smooth harder there
    sm = p.smooth if use_body else max(p.smooth, 1.2)
    sm *= max(1.0, REF_BLOCK / s)                                       # `smooth` counts blocks of the 192 size
    if sm > 0:
        occ = ndi.gaussian_filter(occ.astype(np.float32), sm) > 0.5
    if use_body:
        occ = _body_hands(occ, body, xs, ys, zs, dist, s)
    lab, n = ndi.label(occ)
    if n == 0:
        raise ValueError("No blocks survived. Check that the images show the whole character.")
    if n > 1:
        occ = lab == (int(np.argmax(ndi.sum(occ, lab, range(1, n + 1)))) + 1)
    occ = ndi.binary_fill_holes(occ)

    vol = Volume(occ, np.zeros(occ.shape + (3,), np.uint8), s, cx=nx / 2.0, cz=nz / 2.0)
    vol.frame = f
    # what each side image actually shows at each pixel, as depth: its colour may only go onto blocks
    # at that depth (a hair lock drawn in front of the cheek must not be painted onto the cheek)
    seen = {}
    if use_body:
        for v in names:
            if v not in ("front", "back") and views[v].get("normal") is not None:
                nd = body.near_depth(VIEW_YAW[v])
                seen[v], _ = view_surface(views[v], f, nd, nd)
    cnames = [v for v in names if p.side_color or v in ("front", "back")]
    _color_blocks(vol, f, filt, cnames, _normal_filters(views, cnames, bp), seen)
    used = quantize(vol, p.palette)
    stats = {"blocks": int(occ.sum()), "surface_blocks": int((occ & ~ndi.binary_erosion(occ)).sum()),
             "grid": [nx, ny, nz], "block_m": round(s, 4), "colors": used, "views": names,
             "method": ("normal surfaces" if p.use_normals and fv.get("normal") is not None else "inflation")
                       + (" + rounding" if p.round else "") + (" + body" if use_body else " (no body)"),
             "depth_fit": report, "params": asdict(p)}
    return vol, stats


def _color_blocks(vol: Volume, f: Frame, filt: dict, names: list, nfilt: dict | None = None,
                  seen: dict | None = None):
    """Every view that sees a block contributes its colour, weighted by how squarely it faces the
    surface (cos^3). A single best view leaves hard seams where the choice flips, which is what
    shows from oblique angles; grazing views (streaky colour) get almost no weight. Views from the
    character's right side are mirrored to colour the left side, at a lower weight.
    With normal maps (nfilt), the same blend gives every surface block the image's normal, turned
    from that camera's frame into world axes: the shading detail of the normal map (folds, hair
    strands) on blocks too coarse to carry it as shape."""
    occ = vol.occ
    surf = occ & ~ndi.binary_erosion(occ)
    idx = np.argwhere(surf)
    P = vol.idx_to_world(idx.astype(np.float64))
    # which way a block faces decides which image colours it; a smoother direction than the mesh's
    # keeps that choice from flipping block by block (patches)
    N = smooth_normals(occ, max(1.5, 1.5 * SHADE_SMOOTH / vol.s))[surf]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    s = vol.s
    bp = s * f.scale
    n_bins = (int(IMG_H / bp) + 2) * (int(IMG_W / bp) + 2)

    nfilt = nfilt or {}

    def soft(a):
        """The image without its fine lines (eyes, strands, outlines): only its colour fields."""
        if a.ndim == 2:
            return ndi.gaussian_filter(a, DETAIL_SIGMA)
        return np.stack([ndi.gaussian_filter(a[..., c], DETAIL_SIGMA) for c in range(a.shape[-1])], -1)

    cams = []
    for v in names:
        _, num, den = filt[v]
        yaw = VIEW_YAW[v]
        nn = nfilt.get(v)
        # The front and back images carry the design (face, bow, buttons); a generated side image draws
        # the same features elsewhere, so on a surface between the two it must not win early: a side
        # view counts SIDE_WEIGHT as much, its mirror image less again.
        k = 1.0 if yaw in (0.0, 180.0) else SIDE_WEIGHT
        sb = (soft(num), soft(den), None if nn is None else soft(nn))
        sd = (seen or {}).get(v)
        cams.append((yaw, num, den, k, nn, sb, sd))
        if yaw not in (0.0, 180.0):
            # a mirrored image is the view from the other side; its normals' x flips with it
            flip = np.array([-1.0, 1.0, 1.0], np.float32)
            nm = None if nn is None else nn[:, ::-1] * flip
            sbm = (sb[0][:, ::-1], sb[1][:, ::-1], None if sb[2] is None else sb[2][:, ::-1] * flip)
            cams.append((-yaw, num[:, ::-1], den[:, ::-1], 0.7 * k, nm, sbm, None if sd is None else sd[:, ::-1]))
    n, nc_ = len(P), len(cams)
    W = np.zeros((nc_, n), np.float32)
    C = np.zeros((nc_, n, 3), np.float32)
    Cs = np.zeros((nc_, n, 3), np.float32)                              # without fine lines
    NW = np.zeros((nc_, n, 3), np.float32)
    NWs = np.zeros((nc_, n, 3), np.float32)
    has_n = np.zeros(nc_, bool)

    def to_world(nc, a):
        e = np.array([np.cos(a), 0.0, -np.sin(a)])                         # camera right, world axes
        dvec = np.array([np.sin(a), 0.0, np.cos(a)])                       # toward the camera
        return nc[:, :1] * e + nc[:, 1:2] * np.array([0.0, 1.0, 0.0]) + nc[:, 2:3] * dvec

    W0 = np.zeros((len(cams), n), np.float32)                          # before the depth check
    for ci, (yaw, num, den, k, nn, sb, sd) in enumerate(cams):
        u, v, d = f.project(yaw, x, y, z)
        visible = d >= _front_most(_bins(u, v, bp), d, n_bins) - 1.5 * s
        a = np.radians(yaw)
        facing = np.maximum(N[:, 0] * np.sin(a) + N[:, 2] * np.cos(a), 0)
        w = k * (facing ** 3 + 0.1 * np.abs(N[:, 1]) * (yaw in (0.0, 180.0)))
        dd = _sample(den, u, v)
        w = np.where(visible & (dd > 0.05), w, 0.0)
        W0[ci] = w
        if sd is not None:
            # the image shows something nearer to its camera here: that colour is not this block's
            surf_d = _sample(np.nan_to_num(sd, nan=-9.0), u, v, order=0)
            w = np.where((surf_d > -5) & (d < surf_d - SEEN_TOL), 0.0, w)
        hit = w > 0
        if not hit.any():
            continue
        uh, vh = u[hit], v[hit]
        ds = np.maximum(_sample(sb[1], uh, vh), 1e-3)[:, None]
        W[ci] = w
        C[ci, hit] = np.stack([_sample(num[..., c_], uh, vh) for c_ in range(3)], -1) / dd[hit, None]
        Cs[ci, hit] = np.stack([_sample(sb[0][..., c_], uh, vh) for c_ in range(3)], -1) / ds
        if nn is not None:
            has_n[ci] = True
            NW[ci, hit] = to_world(np.stack([_sample(nn[..., c_], uh, vh) for c_ in range(3)], -1) / dd[hit, None], a)
            NWs[ci, hit] = to_world(np.stack([_sample(sb[2][..., c_], uh, vh) for c_ in range(3)], -1) / ds, a)
    # Colour fields and fine lines are blended differently.
    #  * Fields (the image without its lines) blend smoothly over every view that sees the block:
    #    broad colour cannot be doubled, and a hard switch between views whose fields differ (a side
    #    image drawing the stockings darker) leaves a patchwork.
    #  * Fine lines (eyes, strands, outlines) come from one view at a time: generated views draw them
    #    in slightly different places, and wherever two views both lay down their lines the feature
    #    shows twice. A view keeps its lines only where it clearly owns the surface (its share of the
    #    weight above DETAIL_OWN), fading out over the hand-over zone.
    total = W.sum(0)
    share = W / np.maximum(total, 1e-9)[None]
    dk = np.clip((share - DETAIL_OWN) / (1.0 - DETAIL_OWN) * 2.0, 0.0, 1.0)[..., None]
    color = (W[..., None] * Cs).sum(0) / np.maximum(total, 1e-9)[:, None] + (dk * (C - Cs)).sum(0)
    ntot = (W * has_n[:, None]).sum(0)
    nsum = ((W * has_n[:, None])[..., None] * NWs).sum(0) + (dk * has_n[:, None, None] * (NW - NWs)).sum(0)
    if ntot.any():
        nimg = nsum / (np.linalg.norm(nsum, axis=1, keepdims=True) + 1e-9)
        conf = np.clip(ntot, 0, 1)
        vol.nmap = np.zeros(occ.shape + (3,), np.float32)
        vol.nconf = np.zeros(occ.shape, np.float32)
        vol.nmap[surf] = nimg * conf[:, None]
        vol.nconf[surf] = conf
    miss = total <= 0
    if miss.any() and (~miss).any():
        _, nn = cKDTree(P[~miss]).query(P[miss])
        color[miss] = color[~miss][nn]
    elif miss.all():
        color[:] = 200
    vol.colors[surf] = np.clip(color, 0, 255).astype(np.uint8)
    vol.cconf = np.zeros(occ.shape, np.float32)
    vol.cconf[surf] = np.clip(total, 0, 1)
    inner = occ & ~surf
    if inner.any():
        _, nn = cKDTree(idx).query(np.argwhere(inner))
        vol.colors[inner] = vol.colors[surf][nn]


def quantize(vol: Volume, k: int) -> int:
    """Reduce the block colours to k palette colours (k-means). Returns the number of colours used."""
    cols = vol.colors[vol.occ].astype(np.float32)
    if k <= 0 or len(cols) == 0:
        return int(len(np.unique(cols.astype(np.uint8), axis=0)))
    k = int(min(k, len(np.unique(cols, axis=0))))
    rng = np.random.default_rng(0)
    sample = cols[rng.choice(len(cols), min(len(cols), 20000), replace=False)]
    centres, _ = kmeans2(sample, k, minit="++", seed=0)
    _, lab = cKDTree(centres).query(cols)
    vol.colors[vol.occ] = np.clip(np.round(centres[lab]), 0, 255).astype(np.uint8)
    return int(len(np.unique(lab)))


def _normal_field(occ: np.ndarray, sigma: float = 1.5):
    """Outward normals of the smoothed occupancy as three index-space gradient arrays (world axes)."""
    g = ndi.gaussian_filter(occ.astype(np.float32), sigma)
    gy, gx, gz = np.gradient(g)
    return -gx, gy, -gz


def smooth_normals(occ: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """(H, W, D, 3) unit outward normals of the shape the blocks follow, not of the cube faces."""
    N = np.stack(_normal_field(occ, sigma), -1)
    return N / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9)


def block_mesh(vol: Volume, smooth_shading: bool = True, detail: float = 0.8) -> trimesh.Trimesh:
    """Exposed cube faces only, flat-coloured.
    smooth_shading: every vertex gets the normal of the smoothed shape at its position instead of
    its cube face's normal, so light falls on the stepped surface as on one continuous surface and
    the stair pattern of the cubes does not show up as stripes when seen from an angle.
    detail: how much of the images' normal maps (vol.nmap) is mixed in, 0..1 - normal mapping on
    the blocks, so folds and hair strands smaller than a block still catch the light."""
    occ = np.pad(vol.occ, 1)
    verts, faces, cols, base = [], [], [], 0
    # (axis, direction) -> quad corners in index offsets (iy, ix, iz), CCW seen from outside
    dirs = {
        (2, +1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
        (2, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
        (1, +1): [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
        (1, -1): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
        (0, -1): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],   # top (smaller row = up)
        (0, +1): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
    }
    for (axis, d), corners in dirs.items():
        exposed = occ & ~np.roll(occ, -d, axis=axis)
        exposed[[0, -1], :, :] = False
        exposed[:, [0, -1], :] = False
        exposed[:, :, [0, -1]] = False
        p = np.argwhere(exposed) - 1
        if not len(p):
            continue
        c = vol.colors[p[:, 0], p[:, 1], p[:, 2]]
        quad = np.stack([p + np.array(o) for o in corners], 1).astype(np.float64)
        q = base + np.arange(len(p))[:, None] * 4
        verts.append(quad.reshape(-1, 3))
        faces.append(np.concatenate([q + [0, 1, 2], q + [0, 2, 3]], 0))
        cols.append(np.repeat(c, 4, axis=0))
        base += 4 * len(p)
    C = np.concatenate(cols)
    Vi = np.concatenate(verts) - 0.5                                    # index space, corner positions
    normals = None
    if smooth_shading:
        coords = [Vi[:, 0], Vi[:, 1], Vi[:, 2]]
        normals = np.stack([ndi.map_coordinates(a, coords, order=1, mode="nearest")
                            for a in _normal_field(vol.occ, max(1.5, SHADE_SMOOTH / vol.s))], 1)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
        if detail > 0 and vol.nmap is not None:
            # normalised convolution over the surface blocks around each corner
            wsum = ndi.map_coordinates((vol.nconf > 0).astype(np.float32), coords, order=1, mode="nearest")
            conf = ndi.map_coordinates(vol.nconf, coords, order=1, mode="nearest") / np.maximum(wsum, 1e-6)
            img = np.stack([ndi.map_coordinates(vol.nmap[..., c], coords, order=1, mode="nearest")
                            for c in range(3)], 1)
            img /= np.linalg.norm(img, axis=1, keepdims=True) + 1e-9
            a = (detail * np.clip(conf, 0, 1) * (wsum > 1e-3))[:, None]
            img = np.where((img * normals).sum(1, keepdims=True) < 0, normals, img)   # never face inward
            normals = (1 - a) * normals + a * img
            normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    mesh = trimesh.Trimesh(vol.idx_to_world(Vi), np.concatenate(faces),
                           vertex_colors=np.concatenate([C, np.full((len(C), 1), 255, np.uint8)], 1),
                           vertex_normals=normals, process=False)
    return mesh


# ------------------------------------------------------------------ uploads
def align_to_frame(rgba: np.ndarray, depth: np.ndarray, body: Body):
    """Fit an uploaded (not body-generated) image onto the body's frame: match the silhouette's
    height to the body's and its torso centre line."""
    a = rgba[..., 3] > 127
    ys_, xs_ = np.nonzero(a)
    if len(ys_) == 0:
        raise ValueError("No foreground in the image.")
    top, bot = ys_.min(), ys_.max()
    f = body.frame
    k = min(body.H * f.scale / max(bot - top, 1), 0.96 * IMG_W / max(xs_.max() - xs_.min(), 1))   # wide things too
    band = a[top + int(0.35 * (bot - top)):bot + 1]
    cols = np.nonzero(band)[1]
    cx_src = float(cols.mean()) if len(cols) else a.shape[1] / 2
    tu, tv = f.cx - k * cx_src, f.foot_v - k * bot
    over = max(tu + k * xs_.max() - (IMG_W - 2), 0) + min(tu + k * xs_.min() - 2, 0)
    tu -= over                                                         # off centre, but not cut off
    coeffs = (1 / k, 0, -tu / k, 0, 1 / k, -tv / k)                    # output (u, v) <- input
    im = Image.fromarray(rgba, "RGBA").transform((IMG_W, IMG_H), Image.AFFINE, coeffs, Image.BILINEAR)
    dm = Image.fromarray(depth.astype(np.float32), "F").transform((IMG_W, IMG_H), Image.AFFINE, coeffs,
                                                                   Image.BILINEAR)
    return np.asarray(im), np.asarray(dm, np.float32)


# ------------------------------------------------------------------ voxel editor I/O
def to_editor(vol: Volume, limit_xz: int = 32, limit_y: int = 64) -> dict:
    """The block model in the voxel editor's format (downsampled if taller than the editor allows)."""
    H, W, D = vol.occ.shape
    k = max(1.0, H / limit_y)
    T = int(round(H / k))
    sy = np.minimum(((np.arange(T) + 0.5) * k).astype(int), H - 1)
    sx = np.minimum(((np.arange(int(np.ceil(W / k))) + 0.5) * k).astype(int), W - 1)
    sz = np.minimum(((np.arange(int(np.ceil(D / k))) + 0.5) * k).astype(int), D - 1)
    occ = vol.occ[np.ix_(sy, sx, sz)]
    cols = vol.colors[np.ix_(sy, sx, sz)]
    cxe, cze = vol.cx / k, vol.cz / k
    out = []
    for iy, ix, iz in np.argwhere(occ):
        x, y, z = int(np.floor(ix + 0.5 - cxe + 0.5)), int(T - 1 - iy), int(np.floor(iz + 0.5 - cze + 0.5))
        if abs(x) <= limit_xz and abs(z) <= limit_xz and 0 <= y < limit_y:
            out.append([x, y, z, "#%02x%02x%02x" % tuple(int(c) for c in cols[iy, ix, iz])])
    return {"format": "sculta-voxel", "version": 1, "voxels": out}


def from_editor(data: dict, height_m: float = 1.6) -> Volume:
    vox = data.get("voxels") or []
    if not vox:
        raise ValueError("The voxel project is empty.")
    a = np.array([[v[0], v[1], v[2]] for v in vox], int)
    (xmin, ymin, zmin), (xmax, ymax, zmax) = a.min(0), a.max(0)
    H, W, D = ymax - ymin + 1, xmax - xmin + 1, zmax - zmin + 1
    occ = np.zeros((H, W, D), bool)
    colors = np.zeros((H, W, D, 3), np.uint8)
    for (x, y, z), v in zip(a, vox):
        iy, ix, iz = ymax - y, x - xmin, z - zmin
        occ[iy, ix, iz] = True
        h = str(v[3]).lstrip("#")
        colors[iy, ix, iz] = [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]
    # editor voxel x is centred on x, so world x = x * s  ->  cx = 0.5 - xmin (same for z)
    return Volume(occ, colors, height_m / H, cx=0.5 - xmin, cz=0.5 - zmin)
