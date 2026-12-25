// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 KUMAVINI
//! Clay: round cones and ellipsoids that flow into each other (smooth union) or press into each other
//! (smooth cut). Hands, paws, muzzles and heads come out as one closed skin instead of overlapping pieces.

use crate::field::{dot, sub, Grid, P3};
use rayon::prelude::*;

/// Floats per primitive in the flat array of the C ABI.
pub const STRIDE: usize = 24;

#[derive(Clone, Copy)]
pub enum Shape {
    /// From `a` (radius `ra`) to `b` (radius `rb`).
    Cone { a: P3, b: P3, ra: f32, rb: f32 },
    /// Centre, rows of the rotation world -> local, radii.
    Ball { c: P3, rot: [P3; 3], r: P3 },
}

#[derive(Clone, Copy)]
pub struct Prim {
    pub shape: Shape,
    pub cut: bool,
    /// Width of the blend, in world units.
    pub k: f32,
}

/// `[kind, cut, k, 0, a3, b3, ra, rb, rot9, r3]`; kind 0 = cone, 1 = ellipsoid (centre in `a`).
pub fn parse(v: &[f32]) -> Result<Vec<Prim>, String> {
    if v.is_empty() || v.len() % STRIDE != 0 || v.iter().any(|x| !x.is_finite()) {
        return Err("organic: bad primitive list".into());
    }
    let p = |q: &[f32], i: usize| [q[i], q[i + 1], q[i + 2]];
    v.chunks_exact(STRIDE)
        .map(|q| {
            let shape = if q[0] < 0.5 {
                Shape::Cone { a: p(q, 4), b: p(q, 7), ra: q[10], rb: q[11] }
            } else {
                Shape::Ball { c: p(q, 4), rot: [p(q, 12), p(q, 15), p(q, 18)], r: p(q, 21) }
            };
            let ok = match shape {
                Shape::Cone { ra, rb, .. } => ra > 0.0 && rb > 0.0,
                Shape::Ball { r, .. } => r.iter().all(|x| *x > 0.0),
            };
            if ok { Ok(Prim { shape, cut: q[1] > 0.5, k: q[2].max(0.0) }) } else { Err("organic: radii must be positive".into()) }
        })
        .collect()
}

/// Signed distance, positive inside (approximate for ellipsoids, exact on their surface).
pub fn inside(s: &Shape, p: P3) -> f32 {
    match *s {
        Shape::Cone { a, b, ra, rb } => {
            let (ab, ap) = (sub(b, a), sub(p, a));
            let t = (dot(ap, ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
            let d = [0, 1, 2].map(|i| ap[i] - ab[i] * t);
            ra + (rb - ra) * t - dot(d, d).sqrt()
        }
        Shape::Ball { c, rot, r } => {
            let q = sub(p, c);
            let l = [0, 1, 2].map(|i| dot(rot[i], q) / r[i]);
            let k0 = dot(l, l).sqrt();
            if k0 < 1e-4 {
                return r[0].min(r[1]).min(r[2]);
            }
            let g = [0, 1, 2].map(|i| l[i] / r[i]);
            k0 * (1.0 - k0) / dot(g, g).sqrt()
        }
    }
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.max(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

pub fn value(prims: &[Prim], p: P3) -> f32 {
    let mut d = f32::NEG_INFINITY;
    for q in prims {
        if q.cut && d == f32::NEG_INFINITY {
            continue; // nothing here yet to cut from
        }
        let v = inside(&q.shape, p);
        d = if q.cut {
            -smax(-d, v, q.k)
        } else if d == f32::NEG_INFINITY {
            v
        } else {
            smax(d, v, q.k)
        };
    }
    d
}

/// Box outside which a primitive cannot change the narrow band of the field.
fn reach(q: &Prim, band: f32) -> (P3, P3) {
    let m = band + q.k;
    match q.shape {
        Shape::Cone { a, b, ra, rb } => (
            [0, 1, 2].map(|i| (a[i] - ra).min(b[i] - rb) - m),
            [0, 1, 2].map(|i| (a[i] + ra).max(b[i] + rb) + m),
        ),
        Shape::Ball { c, rot, r } => {
            let e = [0, 1, 2].map(|i| (0..3).map(|j| (rot[j][i] * r[j]).powi(2)).sum::<f32>().sqrt() + m);
            ([0, 1, 2].map(|i| c[i] - e[i]), [0, 1, 2].map(|i| c[i] + e[i]))
        }
    }
}

pub fn build(g: &Grid, prims: &[Prim]) -> Vec<f32> {
    const BAND: f32 = 3.0;
    let mut f = vec![-BAND; g.nx * g.ny * g.nz];
    let boxes: Vec<(P3, P3)> = prims.iter().map(|q| reach(q, BAND * g.s)).collect();
    let near = |list: &[usize], axis: usize, x: f32| -> Vec<usize> {
        list.iter().copied().filter(|i| x >= boxes[*i].0[axis] && x <= boxes[*i].1[axis]).collect()
    };
    let all: Vec<usize> = (0..prims.len()).collect();
    f.par_chunks_mut(g.nx * g.nz).enumerate().for_each(|(iy, slab)| {
        if iy == 0 || iy == g.ny - 1 {
            return;
        }
        let row = near(&all, 1, g.org[1] + iy as f32 * g.s);
        for ix in 1..g.nx - 1 {
            let ids = near(&row, 0, g.org[0] + ix as f32 * g.s);
            let some: Vec<Prim> = ids.iter().map(|i| prims[*i]).collect();
            if some.iter().all(|q| q.cut) {
                continue;
            }
            for iz in 1..g.nz - 1 {
                let p = [g.org[0] + ix as f32 * g.s, g.org[1] + iy as f32 * g.s, g.org[2] + iz as f32 * g.s];
                slab[ix * g.nz + iz] = (value(&some, p) / g.s).clamp(-BAND, BAND);
            }
        }
    });
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    const I: [P3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn blending_fills_the_gap_and_cutting_removes() {
        let ball = |x: f32, k: f32, cut: bool| Prim { shape: Shape::Ball { c: [x, 0.0, 0.0], rot: I, r: [1.0; 3] }, cut, k };
        let (hard, soft) = ([ball(-1.05, 0.0, false), ball(1.05, 0.0, false)], [ball(-1.05, 0.0, false), ball(1.05, 1.0, false)]);
        assert!(value(&hard, [0.0; 3]) < 0.0);
        assert!(value(&soft, [0.0; 3]) > 0.0);
        assert!(value(&[ball(0.0, 0.0, false), ball(0.8, 0.1, true)], [0.5, 0.0, 0.0]) < 0.0);
        assert!(parse(&[0.0; 5]).is_err());
    }
}
