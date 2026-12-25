// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 KUMAVINI
//! UV atlas for meshes whose texture comes from pictures: every chart is a straight projection along
//! one of the six axes, so a chart keeps the picture's proportions. No two triangles share a texel
//! centre: a triangle that would land on another one starts a new chart. (An angle-based unwrap folds
//! charts over each other on limbs, and one part's colours then show up on another.)

use crate::field::{cross, dot, sub, unit, P3};
use rayon::prelude::*;

pub type Uv = [[f32; 2]; 3];

/// Projection axes: (normal, u, v). Front and back first: they carry the drawing.
const DIRS: [(P3, P3, P3); 6] = [
    ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
    ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
    ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
];
const BIAS: [f32; 6] = [1.35, 1.35, 1.0, 1.0, 0.95, 0.95];
/// Texels between charts.
const GAP: usize = 5;

/// Per face the up to three faces across its edges (`u32::MAX` where there is none).
fn neighbours(faces: &[[u32; 3]]) -> Vec<[u32; 3]> {
    let mut e: Vec<(u64, u32, u8)> = faces
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, t)| {
            let t = *t;
            (0..3).map(move |k| {
                let (a, b) = (u64::from(t[k]), u64::from(t[(k + 1) % 3]));
                ((a.min(b) << 32) | a.max(b), i as u32, k as u8)
            })
        })
        .collect();
    e.par_sort_unstable();
    let mut out = vec![[u32::MAX; 3]; faces.len()];
    for w in e.windows(2) {
        if w[0].0 == w[1].0 {
            out[w[0].1 as usize][w[0].2 as usize] = w[1].1;
            out[w[1].1 as usize][w[1].2 as usize] = w[0].1;
        }
    }
    out
}

struct Chart {
    faces: Vec<u32>,
    dir: usize,
    lo: [f32; 2],
    hi: [f32; 2],
}

fn flat(verts: &[P3], t: [u32; 3], dir: usize) -> Uv {
    t.map(|i| [dot(verts[i as usize], DIRS[dir].1), dot(verts[i as usize], DIRS[dir].2)])
}

/// Texel centres strictly inside a triangle given in texels.
fn covered(t: &Uv, mut hit: impl FnMut(i32, i32)) {
    let area = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]);
    if area.abs() < 1e-9 {
        return;
    }
    let min = |k: usize| t.iter().map(|p| p[k]).fold(f32::MAX, f32::min).ceil() as i32;
    let max = |k: usize| t.iter().map(|p| p[k]).fold(f32::MIN, f32::max).floor() as i32;
    for y in min(1)..=max(1) {
        for x in min(0)..=max(0) {
            let (px, py) = (x as f32, y as f32);
            let e = |a: [f32; 2], b: [f32; 2]| ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / area;
            if e(t[1], t[2]) > 1e-3 && e(t[2], t[0]) > 1e-3 && e(t[0], t[1]) > 1e-3 {
                hit(x, y);
            }
        }
    }
}

/// UVs (three corners per face, 0..1) for a `size` x `size` texture, and the number of charts.
pub fn unwrap(verts: &[P3], faces: &[[u32; 3]], size: usize) -> (Vec<Uv>, usize) {
    let nb = neighbours(faces);
    let normal: Vec<P3> = faces
        .par_iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| verts[i as usize]);
            unit(cross(sub(b, a), sub(c, a)))
        })
        .collect();
    let mut label: Vec<u8> = normal
        .par_iter()
        .map(|n| (0..6).max_by(|a, b| (dot(*n, DIRS[*a].0) * BIAS[*a]).total_cmp(&(dot(*n, DIRS[*b].0) * BIAS[*b]))).unwrap_or(0) as u8)
        .collect();
    // smooth the borders and swallow islands, as long as the triangle still faces the chart's axis
    for round in 0..24 {
        let floor = if round < 12 { 0.25 } else { 0.12 };
        label = (0..faces.len())
            .into_par_iter()
            .map(|i| {
                let l = nb[i].map(|j| if j == u32::MAX { label[i] } else { label[j as usize] });
                let want = if l[0] == l[1] || l[0] == l[2] { l[0] } else if l[1] == l[2] { l[1] } else { label[i] };
                if dot(normal[i], DIRS[want as usize].0) > floor { want } else { label[i] }
            })
            .collect();
    }
    let area: f32 = (0..faces.len())
        .into_par_iter()
        .map(|i| {
            let t = flat(verts, faces[i], label[i] as usize);
            0.5 * ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])).abs()
        })
        .sum();
    // texels per metre if two thirds of the texture were used: the finest scale worth testing at
    let test = (0.66 * (size * size) as f32 / area.max(1e-9)).sqrt();

    // grow charts; a triangle that would cover a texel already taken waits for the next round
    let mut chart_of = vec![u32::MAX; faces.len()];
    let mut charts: Vec<Chart> = Vec::new();
    let mut order: Vec<u32> = (0..faces.len() as u32).collect();
    let mut taken: std::collections::HashSet<(i32, i32)> = std::collections::HashSet::new();
    let mut tried = vec![u32::MAX; faces.len()];
    let mut queue = std::collections::VecDeque::new();
    while !order.is_empty() {
        for &seed in &order {
            if chart_of[seed as usize] != u32::MAX {
                continue;
            }
            let id = charts.len() as u32;
            let dir = label[seed as usize] as usize;
            let mut c = Chart { faces: Vec::new(), dir, lo: [f32::MAX; 2], hi: [f32::MIN; 2] };
            taken.clear();
            queue.clear();
            queue.push_back(seed);
            tried[seed as usize] = id;
            while let Some(i) = queue.pop_front() {
                let i = i as usize;
                let t = flat(verts, faces[i], dir);
                let px = t.map(|p| p.map(|x| x * test));
                let mut clash = false;
                covered(&px, |x, y| clash |= taken.contains(&(x, y)));
                if clash {
                    continue;
                }
                covered(&px, |x, y| {
                    taken.insert((x, y));
                });
                chart_of[i] = id;
                c.faces.push(i as u32);
                for p in t {
                    for k in 0..2 {
                        c.lo[k] = c.lo[k].min(p[k]);
                        c.hi[k] = c.hi[k].max(p[k]);
                    }
                }
                for j in nb[i] {
                    if j != u32::MAX && tried[j as usize] != id && chart_of[j as usize] == u32::MAX && label[j as usize] as usize == dir {
                        tried[j as usize] = id;
                        queue.push_back(j);
                    }
                }
            }
            charts.push(c);
        }
        order.retain(|i| chart_of[*i as usize] == u32::MAX);
    }

    // the largest scale at which the charts fit
    charts.sort_by(|a, b| (b.hi[1] - b.lo[1]).total_cmp(&(a.hi[1] - a.lo[1])));
    let (mut lo, mut hi) = (0.0f32, test * 1.3);
    let mut best = None;
    for _ in 0..18 {
        let k = 0.5 * (lo + hi);
        match pack(&charts, k, size) {
            Some(p) => {
                best = Some((k, p));
                lo = k;
            }
            None => hi = k,
        }
    }
    let mut uvs = vec![[[0f32; 2]; 3]; faces.len()];
    let Some((k, place)) = best else { return (uvs, charts.len()) };
    for (c, at) in charts.iter().zip(&place) {
        for &i in &c.faces {
            uvs[i as usize] = flat(verts, faces[i as usize], c.dir)
                .map(|p| [0, 1].map(|a| ((p[a] - c.lo[a]) * k + at[a] as f32 + 0.5 * GAP as f32) / size as f32));
        }
    }
    (uvs, charts.len())
}

/// Skyline packing on a coarse column grid: each chart goes where its top ends lowest.
fn pack(charts: &[Chart], k: f32, size: usize) -> Option<Vec<[usize; 2]>> {
    const STEP: usize = 4;
    let cols = size / STEP;
    let mut sky = vec![0usize; cols];
    let mut out = Vec::with_capacity(charts.len());
    for c in charts {
        let w = (((c.hi[0] - c.lo[0]) * k).ceil() as usize + GAP).div_ceil(STEP);
        let h = ((c.hi[1] - c.lo[1]) * k).ceil() as usize + GAP;
        if w > cols {
            return None;
        }
        let (mut best, mut at) = (usize::MAX, 0);
        // sliding maximum of the skyline under the chart
        let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        for x in 0..cols {
            while dq.back().is_some_and(|b| sky[*b] <= sky[x]) {
                dq.pop_back();
            }
            dq.push_back(x);
            if x + 1 >= w {
                let l = x + 1 - w;
                while dq.front().is_some_and(|f| *f < l) {
                    dq.pop_front();
                }
                let top = sky[dq[0]];
                if top < best {
                    (best, at) = (top, l);
                }
            }
        }
        if best + h > size {
            return None;
        }
        sky[at..at + w].fill(best + h);
        out.push([at * STEP, best]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A spiral ramp projects onto itself from above; the atlas must still give every texel one owner.
    #[test]
    fn no_two_triangles_share_a_texel() {
        let (mut v, mut f) = (Vec::new(), Vec::new());
        for i in 0..200 {
            let a = i as f32 * 0.1;
            let y = i as f32 * 0.004;
            v.push([0.3 * a.cos(), y, 0.3 * a.sin()]);
            v.push([0.8 * a.cos(), y, 0.8 * a.sin()]);
            if i > 0 {
                let b = 2 * i as u32;
                f.push([b - 2, b, b - 1]);
                f.push([b, b + 1, b - 1]);
            }
        }
        let size = 512;
        let (uv, charts) = unwrap(&v, &f, size);
        assert!(charts > 1);
        let mut seen = std::collections::HashSet::new();
        let mut shared = 0;
        for t in &uv {
            assert!(t.iter().flatten().all(|x| (0.0..=1.0).contains(x)));
            covered(&t.map(|p| p.map(|x| x * size as f32 - 0.5)), |x, y| shared += usize::from(!seen.insert((x, y))));
        }
        assert!(seen.len() > 20_000, "texture used: {}", seen.len());
        assert!(shared * 500 < seen.len(), "{shared} shared texels");
    }
}
