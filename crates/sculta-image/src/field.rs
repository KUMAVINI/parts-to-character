// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 KUMAVINI
//! The solid as a scalar field: height maps and silhouettes in, watertight triangles out.
//!
//! World: metres, Y up, the subject faces +Z. Grid index `[iy][ix][iz]`, `iy` = 0 at the bottom.
//! Field values are signed distances in voxels (positive inside), clamped to a narrow band, so the
//! surface is placed between voxels and flat or gently curved areas carry no stair steps.

use rayon::prelude::*;

pub type P3 = [f32; 3];

const BAND: f32 = 3.0;

#[derive(Clone, Copy)]
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Voxel size (m).
    pub s: f32,
    /// World position of voxel (0, 0, 0)'s centre.
    pub org: P3,
}

impl Grid {
    #[inline]
    fn at(&self, iy: usize, ix: usize, iz: usize) -> usize {
        (iy * self.nx + ix) * self.nz + iz
    }
    #[inline]
    fn len(&self) -> usize {
        self.nx * self.ny * self.nz
    }
}

/// A silhouette seen from `yaw`: signed distance (m, positive inside) on an orthographic image.
pub struct Silhouette<'a> {
    pub yaw: f32,
    pub w: usize,
    pub h: usize,
    pub scale: f32,
    pub cx: f32,
    pub foot_v: f32,
    pub dist: &'a [f32],
}

/// Bilinear sample with clamped coordinates; pixel centres sit on whole numbers.
#[inline]
pub fn bilinear(img: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
    let u = u.clamp(0.0, (w - 1) as f32);
    let v = v.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (u as usize, v as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (u - x0 as f32, v - y0 as f32);
    let a = img[y0 * w + x0] * (1.0 - fx) + img[y0 * w + x1] * fx;
    let b = img[y1 * w + x0] * (1.0 - fx) + img[y1 * w + x1] * fx;
    a * (1.0 - fy) + b * fy
}

/// Per-column inputs, `[iy * nx + ix]`: signed outline distance (m), depth of the middle sheet (m), and
/// the SQUARED height of the front and back surface over that sheet (m^2, negative outside).
///
/// Squares, because a round part is `h^2 = R^2 - x^2`: smooth and straight through the outline, where
/// `h` itself has a vertical slope that no grid can hold. Front and back therefore meet in a round edge.
pub struct Columns<'a> {
    pub outline: &'a [f32],
    pub mid: &'a [f32],
    pub front: &'a [f32],
    pub back: &'a [f32],
}

pub fn build(g: &Grid, cols: &Columns<'_>, sils: &[Silhouette<'_>], sigma: f32) -> Vec<f32> {
    let mut f = vec![-BAND; g.len()];
    let inv = 1.0 / g.s;
    let trig: Vec<(f32, f32)> = sils.iter().map(|s| s.yaw.sin_cos()).collect();
    f.par_chunks_mut(g.nx * g.nz).enumerate().for_each(|(iy, slab)| {
        let y = g.org[1] + iy as f32 * g.s;
        for ix in 0..g.nx {
            let c = iy * g.nx + ix;
            let o = cols.outline[c] * inv;
            if o <= -BAND {
                continue;
            }
            let x = g.org[0] + ix as f32 * g.s;
            let slope = |a: &[f32]| {
                let (l, r) = (iy * g.nx + ix.saturating_sub(1), iy * g.nx + (ix + 1).min(g.nx - 1));
                let (d, u) = (iy.saturating_sub(1) * g.nx + ix, (iy + 1).min(g.ny - 1) * g.nx + ix);
                [(a[r] - a[l]) * 0.5 * inv, (a[u] - a[d]) * 0.5 * inv]
            };
            let (mid, gm) = (cols.mid[c], slope(cols.mid));
            let sides = [(cols.front[c], slope(cols.front)), (cols.back[c], slope(cols.back))];
            for iz in 0..g.nz {
                let z = g.org[2] + iz as f32 * g.s;
                // implicit surface h^2 - q^2 = 0, divided by its gradient: a distance near the surface
                let q = z - mid;
                let (h2, gh) = sides[usize::from(q < 0.0)];
                let grad = [gh[0] + 2.0 * q * gm[0], gh[1] + 2.0 * q * gm[1], 2.0 * q];
                let mut d = o.min((h2 - q * q) / dot(grad, grad).sqrt().max(0.5 * g.s) * inv);
                if d <= -BAND {
                    continue;
                }
                for (s, (sn, cs)) in sils.iter().zip(&trig) {
                    let u = s.cx + (x * cs - z * sn) * s.scale - 0.5;
                    let v = s.foot_v - y * s.scale - 0.5;
                    d = d.min(bilinear(s.dist, s.w, s.h, u, v) * inv);
                }
                slab[ix * g.nz + iz] = d.clamp(-BAND, BAND);
            }
        }
    });
    // the grid's own boundary is always outside, so the surface closes
    for iy in 0..g.ny {
        for ix in 0..g.nx {
            for iz in 0..g.nz {
                if iy == 0 || ix == 0 || iz == 0 || iy == g.ny - 1 || ix == g.nx - 1 || iz == g.nz - 1 {
                    f[g.at(iy, ix, iz)] = -BAND;
                } else if ix > 1 && ix < g.nx - 2 && iy > 1 && iy < g.ny - 2 && iz == 1 {
                    // jump over the interior of the row: only its ends are boundary
                    f[g.at(iy, ix, g.nz - 1)] = -BAND;
                    break;
                }
            }
        }
    }
    if sigma > 0.05 {
        blur(g, &mut f, sigma);
    }
    f
}

fn kernel(sigma: f32) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as i32;
    let mut k: Vec<f32> = (-r..=r).map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp()).collect();
    let t: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= t);
    k
}

/// Separable Gaussian on the field (outside the grid counts as outside the solid).
fn blur(g: &Grid, f: &mut Vec<f32>, sigma: f32) {
    let k = kernel(sigma);
    let r = k.len() / 2;
    // z, then x: both inside one y slab
    f.par_chunks_mut(g.nx * g.nz).for_each(|slab| {
        if slab.iter().all(|v| *v <= -BAND) {
            return;
        }
        let mut tmp = vec![0f32; slab.len()];
        for ix in 0..g.nx {
            let row = &slab[ix * g.nz..(ix + 1) * g.nz];
            for iz in 0..g.nz {
                let mut a = 0.0;
                for (j, w) in k.iter().enumerate() {
                    let q = iz + j;
                    a += w * if q < r || q - r >= g.nz { -BAND } else { row[q - r] };
                }
                tmp[ix * g.nz + iz] = a;
            }
        }
        for ix in 0..g.nx {
            let out = &mut slab[ix * g.nz..(ix + 1) * g.nz];
            out.fill(0.0);
            for (j, w) in k.iter().enumerate() {
                let q = ix + j;
                if q < r || q - r >= g.nx {
                    out.iter_mut().for_each(|o| *o -= w * BAND);
                } else {
                    let src = &tmp[(q - r) * g.nz..(q - r + 1) * g.nz];
                    out.iter_mut().zip(src).for_each(|(o, s)| *o += w * s);
                }
            }
        }
    });
    let slab = g.nx * g.nz;
    let mut out = vec![0f32; f.len()];
    out.par_chunks_mut(slab).enumerate().for_each(|(iy, o)| {
        for (j, w) in k.iter().enumerate() {
            let q = iy + j;
            if q < r || q - r >= g.ny {
                o.iter_mut().for_each(|v| *v -= w * BAND);
            } else {
                o.iter_mut().zip(&f[(q - r) * slab..(q - r + 1) * slab]).for_each(|(v, s)| *v += w * s);
            }
        }
    });
    *f = out;
}

/// Drop solid pieces smaller than `keep` of the largest one and fill enclosed cavities.
pub fn clean(g: &Grid, f: &mut [f32], keep: f32) -> usize {
    let mut label = vec![0u32; f.len()];
    let mut sizes = vec![0usize];
    let mut stack: Vec<usize> = Vec::new();
    let steps = [1isize, -1, g.nz as isize, -(g.nz as isize), (g.nx * g.nz) as isize, -((g.nx * g.nz) as isize)];
    let edge = |i: usize| {
        let iz = i % g.nz;
        let ix = (i / g.nz) % g.nx;
        let iy = i / (g.nz * g.nx);
        iz == 0 || ix == 0 || iy == 0 || iz == g.nz - 1 || ix == g.nx - 1 || iy == g.ny - 1
    };
    for start in 0..f.len() {
        if f[start] <= 0.0 || label[start] != 0 {
            continue;
        }
        let id = sizes.len() as u32;
        let mut n = 0;
        label[start] = id;
        stack.push(start);
        while let Some(i) = stack.pop() {
            n += 1;
            if edge(i) {
                continue;
            }
            for d in steps {
                let j = (i as isize + d) as usize;
                if f[j] > 0.0 && label[j] == 0 {
                    label[j] = id;
                    stack.push(j);
                }
            }
        }
        sizes.push(n);
    }
    let top = sizes.iter().copied().max().unwrap_or(0);
    let min = ((top as f32 * keep) as usize).max(1);
    let kept = sizes.iter().filter(|n| **n >= min).count();
    f.par_iter_mut().zip(&label).for_each(|(v, l)| {
        if *l != 0 && sizes[*l as usize] < min {
            *v = -0.5;
        }
    });
    // outside air reached from the corner; anything else that is not solid is a cavity
    let mut air = vec![false; f.len()];
    air[0] = true;
    stack.push(0);
    while let Some(i) = stack.pop() {
        for d in steps {
            let j = i as isize + d;
            if j < 0 || j >= f.len() as isize {
                continue;
            }
            let j = j as usize;
            if f[j] <= 0.0 && !air[j] {
                air[j] = true;
                stack.push(j);
            }
        }
    }
    f.par_iter_mut().zip(&air).for_each(|(v, a)| {
        if *v <= 0.0 && !a {
            *v = 0.5;
        }
    });
    kept
}

/// Marching tetrahedra (six per cube around the main diagonal). Unlike marching cubes it has no
/// ambiguous cases, so the result is always a closed 2-manifold: what Sculta's strict mode asks for.
pub fn extract(g: &Grid, f: &[f32]) -> (Vec<P3>, Vec<[u32; 3]>) {
    // cube corner c = bit0 z, bit1 x, bit2 y
    const TETS: [[usize; 4]; 6] =
        [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];
    let val = |i: usize| {
        let v = f[i];
        if v.abs() < 1e-4 { -1e-4 } else { v }
    };
    let off: Vec<usize> = (0..8).map(|c| g.at(c >> 2, (c >> 1) & 1, c & 1)).collect();
    let key = |a: usize, b: usize| ((a.min(b) as u64) << 32) | a.max(b) as u64;
    let tris: Vec<[u64; 3]> = (0..g.ny - 1)
        .into_par_iter()
        .flat_map_iter(|iy| {
            let mut out: Vec<[u64; 3]> = Vec::new();
            for ix in 0..g.nx - 1 {
                for iz in 0..g.nz - 1 {
                    let b = g.at(iy, ix, iz);
                    let v: [f32; 8] = std::array::from_fn(|c| val(b + off[c]));
                    let inside = v.iter().filter(|x| **x > 0.0).count();
                    if inside == 0 || inside == 8 {
                        continue;
                    }
                    for t in TETS {
                        let (mut p, mut n) = ([0usize; 4], [0usize; 4]);
                        let (mut np, mut nn) = (0, 0);
                        for c in t {
                            if v[c] > 0.0 {
                                p[np] = c;
                                np += 1;
                            } else {
                                n[nn] = c;
                                nn += 1;
                            }
                        }
                        let e = |a: usize, c: usize| key(b + off[a], b + off[c]);
                        let mut push = |q: [u64; 3], ends: [(usize, usize); 3]| {
                            // orient by geometry: the normal points from the inside corners outwards
                            let pos = |(a, c): (usize, usize)| {
                                let t = v[a] / (v[a] - v[c]);
                                let co = |c: usize| [((c >> 1) & 1) as f32, (c >> 2) as f32, (c & 1) as f32];
                                let (pa, pc) = (co(a), co(c));
                                [0, 1, 2].map(|k| pa[k] + (pc[k] - pa[k]) * t.clamp(0.05, 0.95))
                            };
                            let [a, bb, c] = ends.map(pos);
                            let nrm = cross(sub(bb, a), sub(c, a));
                            let co = |c: usize| [((c >> 1) & 1) as f32, (c >> 2) as f32, (c & 1) as f32];
                            let dir = sub(co(ends[0].1), co(ends[0].0));
                            out.push(if dot(nrm, dir) >= 0.0 { q } else { [q[0], q[2], q[1]] });
                        };
                        match np {
                            1 => {
                                let a = p[0];
                                push([e(a, n[0]), e(a, n[1]), e(a, n[2])], [(a, n[0]), (a, n[1]), (a, n[2])]);
                            }
                            3 => {
                                let c = n[0];
                                push([e(p[0], c), e(p[1], c), e(p[2], c)], [(p[0], c), (p[1], c), (p[2], c)]);
                            }
                            2 => {
                                let (a, c) = (p[0], p[1]);
                                let (m, o) = (n[0], n[1]);
                                push([e(a, m), e(a, o), e(c, o)], [(a, m), (a, o), (c, o)]);
                                push([e(a, m), e(c, o), e(c, m)], [(a, m), (c, o), (c, m)]);
                            }
                            _ => {}
                        }
                    }
                }
            }
            out
        })
        .collect();
    let mut keys: Vec<u64> = tris.iter().flatten().copied().collect();
    keys.par_sort_unstable();
    keys.dedup();
    let verts: Vec<P3> = keys
        .par_iter()
        .map(|k| {
            let (a, b) = ((k >> 32) as usize, (k & 0xffff_ffff) as usize);
            let (va, vb) = (val(a), val(b));
            let t = (va / (va - vb)).clamp(0.05, 0.95);
            let co = |i: usize| [(i / g.nz) % g.nx, i / (g.nz * g.nx), i % g.nz].map(|c| c as f32);
            let (pa, pb) = (co(a), co(b));
            [0, 1, 2].map(|c| g.org[c] + g.s * (pa[c] + (pb[c] - pa[c]) * t))
        })
        .collect();
    let faces = tris
        .par_iter()
        .map(|t| t.map(|k| keys.binary_search(&k).map_or(0, |i| i as u32)))
        .collect();
    (verts, faces)
}

/// Taubin smoothing: removes the sampling pattern of the grid without shrinking the shape.
pub fn taubin(verts: &mut Vec<P3>, faces: &[[u32; 3]], iters: usize) {
    if iters == 0 {
        return;
    }
    let n = verts.len();
    let mut edges: Vec<(u32, u32)> =
        faces.par_iter().flat_map_iter(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).collect();
    edges.par_sort_unstable(); // closed and oriented: every neighbour appears once as a directed edge
    let mut start = vec![0usize; n + 1];
    for e in &edges {
        start[e.0 as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    for it in 0..iters * 2 {
        let k = if it % 2 == 0 { 0.5f32 } else { -0.53 };
        let next = (0..n)
            .into_par_iter()
            .map(|i| {
                let nb = &edges[start[i]..start[i + 1]];
                if nb.is_empty() {
                    return verts[i];
                }
                let mut m = [0f32; 3];
                for e in nb {
                    let q = verts[e.1 as usize];
                    (0..3).for_each(|c| m[c] += q[c]);
                }
                [0, 1, 2].map(|c| verts[i][c] + k * (m[c] / nb.len() as f32 - verts[i][c]))
            })
            .collect();
        *verts = next;
    }
}

#[inline]
pub fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn dot(a: P3, b: P3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: P3, b: P3) -> P3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn unit(a: P3) -> P3 {
    let l = dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Area-weighted vertex normals.
pub fn vertex_normals(verts: &[P3], faces: &[[u32; 3]]) -> Vec<P3> {
    let mut n = vec![[0f32; 3]; verts.len()];
    for t in faces {
        let [a, b, c] = t.map(|i| verts[i as usize]);
        let k = cross(sub(b, a), sub(c, a));
        for i in t {
            (0..3).for_each(|j| n[*i as usize][j] += k[j]);
        }
    }
    n.par_iter_mut().for_each(|v| *v = unit(*v));
    n
}
