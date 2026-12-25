// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 KUMAVINI
//! Orthographic rasteriser and texture baking: the input images are projected onto the mesh.

use crate::field::{bilinear, cross, dot, sub, unit, P3};
use rayon::prelude::*;

/// An orthographic camera at `yaw` (and `pitch`) looking at the Y axis.
#[derive(Clone, Copy)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub w: usize,
    pub h: usize,
    pub scale: f32,
    pub cx: f32,
    pub foot_v: f32,
}

impl Camera {
    pub fn axes(&self) -> (P3, P3, P3) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        ([cy, 0.0, -sy], [-sy * sp, cp, -cy * sp], [sy * cp, sp, cy * cp])
    }
    /// Image position (pixel centres on whole numbers) and depth toward the camera.
    #[inline]
    fn project(&self, ax: &(P3, P3, P3), p: P3) -> P3 {
        [
            self.cx + dot(p, ax.0) * self.scale - 0.5,
            self.foot_v - dot(p, ax.1) * self.scale - 0.5,
            dot(p, ax.2),
        ]
    }
}

/// Calls `put(x, y, [b0, b1, b2])` for every pixel centre a 2D triangle covers.
#[inline]
fn raster(t: [[f32; 2]; 3], w: usize, h: usize, grow: f32, mut put: impl FnMut(usize, usize, [f32; 3])) {
    let area = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]);
    if area.abs() < 1e-12 {
        return;
    }
    let lo = |k: usize| t.iter().map(|p| p[k]).fold(f32::MAX, f32::min) - grow;
    let hi = |k: usize| t.iter().map(|p| p[k]).fold(f32::MIN, f32::max) + grow;
    let (x0, y0) = (lo(0).ceil().max(0.0) as usize, lo(1).ceil().max(0.0) as usize);
    let (x1, y1) = (hi(0).floor().min(w as f32 - 1.0), hi(1).floor().min(h as f32 - 1.0));
    if x1 < 0.0 || y1 < 0.0 {
        return;
    }
    // `grow` widens the triangle by that many pixels (texel gutters), in barycentric units per edge
    let len = |a: usize, b: usize| (t[a][0] - t[b][0]).hypot(t[a][1] - t[b][1]);
    let tol = [len(1, 2), len(2, 0), len(0, 1)].map(|l| -(1e-5 + grow * l / area.abs()));
    for y in y0..=y1 as usize {
        for x in x0..=x1 as usize {
            let (px, py) = (x as f32, y as f32);
            let e = |a: [f32; 2], b: [f32; 2]| ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / area;
            let b = [e(t[1], t[2]), e(t[2], t[0]), e(t[0], t[1])];
            if b[0] >= tol[0] && b[1] >= tol[1] && b[2] >= tol[2] {
                put(x, y, b);
            }
        }
    }
}

pub struct ZBuffer {
    pub z: Vec<f32>,
    pub tri: Vec<u32>,
    pub bary: Vec<[f32; 2]>,
}

pub fn zbuffer(cam: &Camera, verts: &[P3], faces: &[[u32; 3]]) -> ZBuffer {
    let ax = cam.axes();
    let p: Vec<P3> = verts.par_iter().map(|v| cam.project(&ax, *v)).collect();
    let n = cam.w * cam.h;
    let mut zb = ZBuffer { z: vec![f32::MIN; n], tri: vec![u32::MAX; n], bary: vec![[0.0; 2]; n] };
    for (ti, t) in faces.iter().enumerate() {
        let q = t.map(|i| p[i as usize]);
        raster(q.map(|v| [v[0], v[1]]), cam.w, cam.h, 0.0, |x, y, b| {
            let z = b[0] * q[0][2] + b[1] * q[1][2] + b[2] * q[2][2];
            let i = y * cam.w + x;
            if z > zb.z[i] {
                zb.z[i] = z;
                zb.tri[i] = ti as u32;
                zb.bary[i] = [b[0], b[1]];
            }
        });
    }
    zb
}

/// One input image. `rgb` is planar (3 * w * h), already extended past the outline; `low` is the same
/// image without its fine lines; `alpha` says where the image may be used (0..1).
pub struct View<'a> {
    pub cam: Camera,
    pub weight: f32,
    /// Largest colour difference (0..255) from the surrounding colours still accepted; 0 = no check.
    pub tolerance: f32,
    pub rgb: &'a [f32],
    pub low: &'a [f32],
    pub alpha: &'a [f32],
}

struct Sampler<'a> {
    v: &'a View<'a>,
    ax: (P3, P3, P3),
    z: ZBuffer,
}

impl Sampler<'_> {
    /// (facing, u, v) if the point is seen by this view.
    #[inline]
    fn see(&self, p: P3, n: P3, bias: f32) -> Option<(f32, f32, f32)> {
        let facing = dot(n, self.ax.2);
        if facing <= 0.02 {
            return None;
        }
        let q = self.v.cam.project(&self.ax, p);
        let (w, h) = (self.v.cam.w, self.v.cam.h);
        if q[0] < 0.0 || q[1] < 0.0 || q[0] > (w - 1) as f32 || q[1] > (h - 1) as f32 {
            return None;
        }
        let i = q[1].round() as usize * w + q[0].round() as usize;
        // steep surfaces change depth inside one pixel
        let slack = bias + (1.0 / facing).min(8.0) / self.v.cam.scale;
        (self.z.z[i] <= q[2] + slack).then_some((facing, q[0], q[1]))
    }
    #[inline]
    fn rgb(&self, planar: &[f32], u: f32, v: f32) -> P3 {
        let (w, h) = (self.v.cam.w, self.v.cam.h);
        [0, 1, 2].map(|c| bilinear(&planar[c * w * h..(c + 1) * w * h], w, h, u, v))
    }
    #[inline]
    fn alpha(&self, u: f32, v: f32) -> f32 {
        bilinear(self.v.alpha, self.v.cam.w, self.v.cam.h, u, v)
    }
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bake the views into a `size` x `size` RGB texture. `uvs` holds three corners per face.
///
/// * Broad colour blends over every view that sees the surface; where none does squarely it spreads
///   over the mesh from the places that are known, so sides get plausible colour instead of streaks.
/// * Fine lines come from one view only, and only where it faces the surface: two views never draw
///   an eye twice, and a grazing view never smears one across the side.
pub fn bake(verts: &[P3], faces: &[[u32; 3]], normals: &[P3], uvs: &[[[f32; 2]; 3]], views: &[View<'_>], size: usize) -> Vec<u8> {
    let ext = verts.iter().fold(0f32, |m, v| m.max(v[1])).max(1e-3);
    let bias = ext * 0.004;
    let samplers: Vec<Sampler<'_>> = views
        .par_iter()
        .map(|v| Sampler { v, ax: v.cam.axes(), z: zbuffer(&v.cam, verts, faces) })
        .collect();

    // 1. broad colour per vertex from the trusted views, spread over the mesh
    let seen = |p: P3, n: P3, base: Option<P3>| -> Vec<(usize, f32, f32, f32, f32)> {
        let mut out = Vec::with_capacity(samplers.len());
        for (i, s) in samplers.iter().enumerate() {
            let Some((facing, u, v)) = s.see(p, n, bias) else { continue };
            let mut w = s.v.weight * facing.powi(3) * s.alpha(u, v);
            if s.v.tolerance > 0.0 {
                let Some(b) = base else { continue };
                let d = sub(s.rgb(s.v.low, u, v), b);
                w *= 1.0 - smoothstep(0.6, 1.4, dot(d, d).sqrt() / s.v.tolerance);
            }
            if w > 1e-5 {
                out.push((i, w, facing, u, v));
            }
        }
        out
    };
    let known: Vec<(P3, f32)> = verts
        .par_iter()
        .zip(normals)
        .map(|(p, n)| {
            let (mut c, mut t) = ([0f32; 3], 0f32);
            for (i, w, _, u, v) in seen(*p, *n, None) {
                let q = samplers[i].rgb(samplers[i].v.low, u, v);
                (0..3).for_each(|k| c[k] += w * q[k]);
                t += w;
            }
            if t > 0.0 { (c.map(|x| x / t), t.min(1.0)) } else { ([0.0; 3], 0.0) }
        })
        .collect();
    let base = spread(&known, faces);

    // 2. every texel
    let mut owner: Vec<(u32, [f32; 3])> = vec![(u32::MAX, [0.0; 3]); size * size];
    let k = size as f32;
    for pass in 0..2 {
        // gutters first, the triangles' own texels over them
        let grow = if pass == 0 { 2.0 } else { 0.0 };
        for (ti, uv) in uvs.iter().enumerate() {
            raster(uv.map(|p| [p[0] * k - 0.5, p[1] * k - 0.5]), size, size, grow, |x, y, b| {
                owner[y * size + x] = (ti as u32, b);
            });
        }
    }
    let mut out = vec![0u8; size * size * 3];
    out.par_chunks_mut(3).zip(&owner).for_each(|(px, (ti, b))| {
        if *ti == u32::MAX {
            return;
        }
        let t = faces[*ti as usize];
        let mix = |a: &[P3]| {
            let q = t.map(|i| a[i as usize]);
            [0, 1, 2].map(|c| b[0] * q[0][c] + b[1] * q[1][c] + b[2] * q[2][c])
        };
        let (p, n, bc) = (mix(verts), unit(mix(normals)), mix(&base));
        let hits = seen(p, n, Some(bc));
        let total: f32 = hits.iter().map(|h| h.1).sum();
        // the spread colour stands in with a small constant weight: it decides only where nothing sees well
        let w0 = 0.03;
        let mut c = bc.map(|x| x * w0);
        for (i, w, _, u, v) in &hits {
            let q = samplers[*i].rgb(samplers[*i].v.low, *u, *v);
            (0..3).for_each(|j| c[j] += w * q[j]);
        }
        c = c.map(|x| x / (total + w0));
        for (i, w, facing, u, v) in &hits {
            let s = &samplers[*i];
            let own = smoothstep(0.55, 0.8, w / total) * smoothstep(0.2, 0.45, *facing) * s.alpha(*u, *v);
            if own > 0.0 {
                let (hi, lo) = (s.rgb(s.v.rgb, *u, *v), s.rgb(s.v.low, *u, *v));
                (0..3).for_each(|j| c[j] += own * (hi[j] - lo[j]));
            }
        }
        (0..3).for_each(|j| px[j] = c[j].round().clamp(0.0, 255.0) as u8);
    });
    pad(&mut out, &owner, size);
    out
}

/// Harmonic-like spread of known vertex colours over the mesh (known ones keep their colour).
fn spread(known: &[(P3, f32)], faces: &[[u32; 3]]) -> Vec<P3> {
    let n = known.len();
    let mut edges: Vec<(u32, u32)> = faces
        .iter()
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0]), (t[1], t[0]), (t[2], t[1]), (t[0], t[2])])
        .collect();
    edges.par_sort_unstable();
    edges.dedup();
    let mut start = vec![0usize; n + 1];
    edges.iter().for_each(|e| start[e.0 as usize + 1] += 1);
    (0..n).for_each(|i| start[i + 1] += start[i]);
    // nearest known colour first (breadth first), then relax
    let mut col: Vec<P3> = known.iter().map(|k| k.0).collect();
    let mut done: Vec<bool> = known.iter().map(|k| k.1 > 0.05).collect();
    let mut front: Vec<u32> = (0..n as u32).filter(|i| done[*i as usize]).collect();
    if front.is_empty() {
        return vec![[190.0; 3]; n];
    }
    while !front.is_empty() {
        let mut next = Vec::new();
        for i in front {
            for e in &edges[start[i as usize]..start[i as usize + 1]] {
                let j = e.1 as usize;
                if !done[j] {
                    done[j] = true;
                    col[j] = col[i as usize];
                    next.push(e.1);
                }
            }
        }
        front = next;
    }
    let mean = {
        let (mut m, mut c) = ([0f32; 3], 0f32);
        for k in known.iter().filter(|k| k.1 > 0.05) {
            (0..3).for_each(|j| m[j] += k.0[j]);
            c += 1.0;
        }
        m.map(|x| x / c.max(1.0))
    };
    done.iter().enumerate().filter(|d| !*d.1).for_each(|(i, _)| col[i] = mean);
    for _ in 0..60 {
        col = (0..n)
            .into_par_iter()
            .map(|i| {
                let keep = smoothstep(0.02, 0.3, known[i].1);
                let nb = &edges[start[i]..start[i + 1]];
                if keep >= 1.0 || nb.is_empty() {
                    return col[i];
                }
                let mut m = [0f32; 3];
                nb.iter().for_each(|e| (0..3).for_each(|c| m[c] += col[e.1 as usize][c]));
                [0, 1, 2].map(|c| keep * known[i].0[c] + (1.0 - keep) * m[c] / nb.len() as f32)
            })
            .collect();
    }
    col
}

/// Fill the empty texels from their neighbours so mip-maps do not pull in black.
fn pad(img: &mut [u8], owner: &[(u32, [f32; 3])], size: usize) {
    let mut have: Vec<bool> = owner.iter().map(|o| o.0 != u32::MAX).collect();
    let mut front: Vec<usize> = (0..have.len()).filter(|i| have[*i]).collect();
    while !front.is_empty() {
        let mut next = Vec::new();
        for i in front {
            let (x, y) = (i % size, i / size);
            let c = [img[i * 3], img[i * 3 + 1], img[i * 3 + 2]];
            let mut go = |j: usize| {
                if !have[j] {
                    have[j] = true;
                    img[j * 3..j * 3 + 3].copy_from_slice(&c);
                    next.push(j);
                }
            };
            if x > 0 { go(i - 1) }
            if x + 1 < size { go(i + 1) }
            if y > 0 { go(i - size) }
            if y + 1 < size { go(i + size) }
        }
        front = next;
    }
}

/// Shaded preview (RGBA). `tex` = (pixels, size); without it a clay colour is used.
pub fn render(cam: &Camera, verts: &[P3], faces: &[[u32; 3]], normals: &[P3], uvs: &[[[f32; 2]; 3]], tex: Option<(&[u8], usize)>, shade: f32) -> Vec<u8> {
    let zb = zbuffer(cam, verts, faces);
    let ax = cam.axes();
    let light = unit([0, 1, 2].map(|c| 0.45 * ax.0[c] + 0.6 * ax.1[c] + 0.75 * ax.2[c]));
    let mut out = vec![0u8; cam.w * cam.h * 4];
    out.par_chunks_mut(4).enumerate().for_each(|(i, px)| {
        let ti = zb.tri[i];
        if ti == u32::MAX {
            return;
        }
        let t = faces[ti as usize];
        let b = [zb.bary[i][0], zb.bary[i][1], 1.0 - zb.bary[i][0] - zb.bary[i][1]];
        let q = t.map(|k| normals[k as usize]);
        let mut n = unit([0, 1, 2].map(|c| b[0] * q[0][c] + b[1] * q[1][c] + b[2] * q[2][c]));
        if dot(n, ax.2) < 0.0 {
            let p = t.map(|k| verts[k as usize]);
            n = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])));
        }
        let mut c = [214f32; 3];
        if let (Some((tx, size)), Some(uv)) = (tex, uvs.get(ti as usize)) {
            let at = |k: usize| (b[0] * uv[0][k] + b[1] * uv[1][k] + b[2] * uv[2][k]) * size as f32;
            let (x, y) = ((at(0) as usize).min(size - 1), (at(1) as usize).min(size - 1));
            let j = (y * size + x) * 3;
            c = [tx[j], tx[j + 1], tx[j + 2]].map(f32::from);
        }
        let l = 1.0 - shade + shade * (0.25 + 0.75 * dot(n, light).max(0.0)) * 1.15;
        (0..3).for_each(|k| px[k] = (c[k] * l).clamp(0.0, 255.0) as u8);
        px[3] = 255;
    });
    out
}
