// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 KUMAVINI
//! Drawn surface patterns for tubes: fishnet, ribs, tapering animal stripes, dipped ends and necklines.
//! Computed on the surface itself (millimetre-true periods), so they do not stretch where a limb narrows.

use crate::field::{cross, dot, sub, unit, P3};
use rayon::prelude::*;

/// Floats per layer: `kind, r, g, b, y0, y1, a, b, c, d, e`.
pub const STRIDE: usize = 11;

const TAU: f32 = std::f32::consts::TAU;

fn frac(x: f32) -> f32 {
    x - x.floor()
}

/// `p` is a grid of `nv * nu` surface points, closed in `u`. Returns `h * w` RGB.
/// kinds: 0 net (period, width, stretch), 1 ribs (period, width), 2 stripes (period, width, from, reach),
/// 3 beyond (threshold, 1 = by height / 0 = along, jag, teeth, softness), 4 vee (top, slope, centre x),
/// 5 cel shadow: colour = factors, (threshold, y above which all is shadow); light as in template_head.light.
pub fn draw(p: &[P3], nv: usize, nu: usize, w: usize, h: usize, pad: f32, base: P3, layers: &[f32]) -> Vec<u8> {
    let at = |i: usize, j: usize| p[i * nu + j % nu];
    let len = |a: P3, b: P3| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    let girth = (0..nv).map(|i| (0..nu).map(|j| len(at(i, j), at(i, j + 1))).sum::<f32>()).sum::<f32>() / nv as f32;
    let centre: Vec<P3> = (0..nv).map(|i| [0, 1, 2].map(|k| (0..nu).map(|j| at(i, j)[k]).sum::<f32>() / nu as f32)).collect();
    let mut along = vec![0f32; nv];
    for i in 1..nv {
        along[i] = along[i - 1] + len(centre[i], centre[i - 1]);
    }
    let total = along[nv - 1];
    let mut zs: Vec<f32> = p.iter().map(|q| q[2]).collect();
    zs.sort_unstable_by(f32::total_cmp);
    let front = zs[zs.len() / 2];
    let mut out = vec![0u8; w * h * 3];
    out.par_chunks_mut(w * 3).enumerate().for_each(|(row, px)| {
        let v = ((row as f32 / (h - 1) as f32 - pad) / (1.0 - 2.0 * pad)).clamp(0.0, 1.0);
        let fv = v * (nv - 1) as f32;
        let i = (fv as usize).min(nv - 2);
        let ti = fv - i as f32;
        let run = along[i] + (along[i + 1] - along[i]) * ti;
        for col in 0..w {
            let u = col as f32 / (w - 1) as f32;
            let fu = u * nu as f32;
            let j = (fu as usize).min(nu - 1);
            let tj = fu - j as f32;
            let q = [0, 1, 2].map(|k| {
                (at(i, j)[k] * (1.0 - tj) + at(i, j + 1)[k] * tj) * (1.0 - ti) + (at(i + 1, j)[k] * (1.0 - tj) + at(i + 1, j + 1)[k] * tj) * ti
            });
            let mut c = base;
            for l in layers.chunks_exact(STRIDE) {
                let (a, b, x, d, e) = (l[6], l[7], l[8], l[9], l[10]);
                let m = (q[1] - l[4] + 0.5).clamp(0.0, 1.0) * (l[5] - q[1] + 0.5).clamp(0.0, 1.0);
                let k = match l[0] as u32 {
                    0 => {
                        let n = (girth / a).round().max(1.0);
                        let (s, t) = (u * n, run / a * x);
                        let r = (frac(s + t) - 0.5).abs().min((frac(s - t) - 0.5).abs());
                        ((b - r) / 0.03 + 0.5).clamp(0.0, 1.0) * m
                    }
                    1 => {
                        let n = (girth / a).round().max(1.0);
                        ((b - (frac(u * n) - 0.5).abs()) / 0.05 + 0.5).clamp(0.0, 1.0) * m
                    }
                    2 => {
                        let s = ((TAU * (u - x)).cos() + d) / (1.0 + d);
                        let wide = b * s.clamp(0.0, 1.0).powf(0.6);
                        let t = run / a + 0.18 * (TAU * u * 2.0 + 1.0).sin() + 0.05 * (TAU * u * 5.0).sin();
                        if wide > 0.02 { ((wide - (frac(t) - 0.5).abs()) / 0.04 + 0.5).clamp(0.0, 1.0) * m } else { 0.0 }
                    }
                    3 => {
                        let jag = x * (frac(u * d) - 0.5).abs() * 2.0;
                        let s = if b > 0.5 { q[1] - a } else { run - a * total } + jag;
                        (s / e + 0.5).clamp(0.0, 1.0)
                    }
                    5 => {
                        let (s, t) = (sub(at(i, j + 1), at(i, j + nu - 1)), sub(at((i + 1).min(nv - 1), j), at(i.saturating_sub(1), j)));
                        let (s2, t2) = (sub(at(i + 1, j + 2), at(i + 1, j)), sub(at((i + 2).min(nv - 1), j + 1), at(i, j + 1)));
                        let bend = |n: usize| (s[n] * (1.0 - tj) + s2[n] * tj, t[n] * (1.0 - ti) + t2[n] * ti);
                        let e: [(f32, f32); 3] = [bend(0), bend(1), bend(2)];
                        let mut n = unit(cross(e.map(|k| k.0), e.map(|k| k.1)));
                        let mid = [0, 1, 2].map(|k| centre[i][k] * (1.0 - ti) + centre[i + 1][k] * ti);
                        if dot(n, sub(q, mid)) < 0.0 {
                            n = n.map(|k| -k);
                        }
                        let light = (-0.5 * n[1] + 0.55 * n[2].abs() - 0.3 * n[0]).min(a + (q[1] - b) * 0.02);
                        let k = ((a - light) / 0.012 + 0.5).clamp(0.0, 1.0);
                        c = [0, 1, 2].map(|m| c[m] * (1.0 - k + k * l[1 + m]));
                        0.0
                    }
                    _ => {
                        if q[2] > front { (a - (q[0] - x).abs() * b - q[1] + 0.5).clamp(0.0, 1.0) } else { 0.0 }
                    }
                };
                c = [0, 1, 2].map(|n| c[n] * (1.0 - k) + l[1 + n] * k);
            }
            (0..3).for_each(|n| px[col * 3 + n] = c[n].clamp(0.0, 255.0) as u8);
        }
    });
    out
}
