// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 KUMAVINI
//! Fast first-stage mesh reduction (quadric edge collapse on flat arrays).
//!
//! Sculta's own `decimate_mesh` checks every collapse against the rest of the surface for
//! self-intersections. That is what the final mesh deserves, but on the half a million small
//! triangles that come out of the grid it takes most of the build. This pass takes the bulk away;
//! Sculta's guarded pass finishes the job. It keeps the mesh a closed manifold (link condition) and
//! rejects collapses that turn a triangle by more than about 60 degrees.

use crate::field::{cross, dot, sub, unit, P3};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

type Q = [f64; 10];

fn plane_q(n: P3, p: P3, w: f64) -> Q {
    let [a, b, c] = n.map(f64::from);
    let d = -(a * f64::from(p[0]) + b * f64::from(p[1]) + c * f64::from(p[2]));
    [a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d].map(|x| x * w)
}

fn eval(q: &Q, p: P3) -> f64 {
    let [x, y, z] = p.map(f64::from);
    (x * (q[0] * x + 2.0 * (q[1] * y + q[2] * z + q[3]))
        + y * (q[4] * y + 2.0 * (q[5] * z + q[6]))
        + z * (q[7] * z + 2.0 * q[8])
        + q[9])
        .max(0.0)
}

/// Best position for the merged vertex: the quadric's minimum if it is near the edge.
fn place(q: &Q, a: P3, b: P3) -> (f64, P3) {
    let mid = [0, 1, 2].map(|k| 0.5 * (a[k] + b[k]));
    let mut best = (eval(q, mid), mid);
    let (c00, c01, c02) = (q[4] * q[7] - q[5] * q[5], q[2] * q[5] - q[1] * q[7], q[1] * q[5] - q[2] * q[4]);
    let det = q[0] * c00 + q[1] * c01 + q[2] * c02;
    let tr = q[0] + q[4] + q[7];
    if det > 1e-4 * tr * tr * tr / 27.0 {
        let (c11, c12, c22) = (q[0] * q[7] - q[2] * q[2], q[1] * q[2] - q[0] * q[5], q[0] * q[4] - q[1] * q[1]);
        let (x, y, z) = (-q[3], -q[6], -q[8]);
        let p = [
            ((c00 * x + c01 * y + c02 * z) / det) as f32,
            ((c01 * x + c11 * y + c12 * z) / det) as f32,
            ((c02 * x + c12 * y + c22 * z) / det) as f32,
        ];
        let e = sub(a, b);
        let d = sub(p, mid);
        if dot(d, d) <= dot(e, e) {
            let c = eval(q, p);
            if c < best.0 {
                best = (c, p);
            }
        }
    }
    let e = sub(a, b);
    // a small preference for short edges keeps triangles well shaped where the surface is flat
    (best.0 + 2e-3 * f64::from(dot(e, e)), best.1)
}

struct Item {
    cost: f64,
    u: u32,
    v: u32,
    stamp: u32,
    p: P3,
}
impl PartialEq for Item {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost.total_cmp(&self.cost).then_with(|| (o.u, o.v).cmp(&(self.u, self.v)))
    }
}

/// Reduce a closed triangle mesh to about `goal` faces. Lengths should be in voxels.
pub fn simplify(verts: &mut Vec<P3>, faces: &mut Vec<[u32; 3]>, goal: usize) {
    if faces.len() > goal * 4 {
        in_blocks(verts, faces, goal * 5 / 2);
    }
    let free = vec![false; verts.len()];
    collapse(verts, faces, &free, goal);
}

/// Edge length of the blocks simplified side by side, in voxels.
const BLOCK: f32 = 40.0;

/// Cut the mesh into blocks and simplify them in parallel. Vertices shared between blocks stay where
/// they are, so the pieces still fit together; the pass over the whole mesh cleans up those seams.
fn in_blocks(verts: &mut Vec<P3>, faces: &mut Vec<[u32; 3]>, goal: usize) {
    let mut blocks: std::collections::BTreeMap<[i32; 3], Vec<[u32; 3]>> = std::collections::BTreeMap::new();
    let mut owner = vec![[i32::MIN; 3]; verts.len()];
    let mut shared = vec![false; verts.len()];
    for t in faces.iter() {
        let key = verts[t[0] as usize].map(|x| (x / BLOCK).floor() as i32);
        blocks.entry(key).or_default().push(*t);
        for k in t.map(|k| k as usize) {
            if owner[k][0] == i32::MIN {
                owner[k] = key;
            } else if owner[k] != key {
                shared[k] = true;
            }
        }
    }
    let ratio = goal as f64 / faces.len() as f64;
    let source = &*verts;
    let done: Vec<(Vec<P3>, Vec<[u32; 3]>, Vec<u32>)> = blocks
        .into_values()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|mut tris| {
            // local numbering, shared vertices first so that they can be found again afterwards
            let mut ids: Vec<u32> = tris.iter().flatten().copied().collect();
            ids.sort_unstable_by_key(|k| (!shared[*k as usize], *k));
            ids.dedup();
            let map: std::collections::HashMap<u32, u32> = ids.iter().zip(0u32..).map(|(k, i)| (*k, i)).collect();
            tris.iter_mut().flatten().for_each(|k| *k = map[k]);
            let mut v: Vec<P3> = ids.iter().map(|k| source[*k as usize]).collect();
            let lock: Vec<bool> = ids.iter().map(|k| shared[*k as usize]).collect();
            let want = (tris.len() as f64 * ratio) as usize;
            let kept = collapse(&mut v, &mut tris, &lock, want);
            let back = kept.into_iter().map(|k| if lock[k as usize] { ids[k as usize] } else { u32::MAX }).collect();
            (v, tris, back)
        })
        .collect();
    let mut seam = vec![u32::MAX; verts.len()];
    let (mut out_v, mut out_f) = (Vec::new(), Vec::new());
    for (v, f, back) in done {
        let ids: Vec<u32> = v
            .iter()
            .zip(back)
            .map(|(p, old)| {
                if old != u32::MAX && seam[old as usize] != u32::MAX {
                    return seam[old as usize];
                }
                out_v.push(*p);
                let id = out_v.len() as u32 - 1;
                if old != u32::MAX {
                    seam[old as usize] = id;
                }
                id
            })
            .collect();
        out_f.extend(f.iter().map(|t| t.map(|k| ids[k as usize])));
    }
    *verts = out_v;
    *faces = out_f;
}

/// Collapse edges between vertices that are not locked. Returns the old index of every vertex left.
fn collapse(verts: &mut Vec<P3>, faces: &mut Vec<[u32; 3]>, lock: &[bool], goal: usize) -> Vec<u32> {
    if faces.len() <= goal {
        return (0..verts.len() as u32).collect();
    }
    let n = verts.len();
    let mut q: Vec<Q> = vec![[0.0; 10]; n];
    let mut fans: Vec<Vec<u32>> = vec![Vec::with_capacity(8); n];
    for (i, t) in faces.iter().enumerate() {
        let [a, b, c] = t.map(|k| verts[k as usize]);
        let m = cross(sub(b, a), sub(c, a));
        let area = f64::from(dot(m, m).sqrt()) * 0.5;
        let pq = plane_q(unit(m), a, area);
        for k in t {
            q[*k as usize].iter_mut().zip(&pq).for_each(|(x, y)| *x += y);
            fans[*k as usize].push(i as u32);
        }
    }
    let mut stamp = vec![0u32; n];
    let mut dead_v = vec![false; n];
    let mut dead_f = vec![false; faces.len()];
    let score = |u: u32, v: u32, q: &[Q], verts: &[P3], stamp: &[u32]| {
        let (a, b) = (u as usize, v as usize);
        let s: Q = std::array::from_fn(|k| q[a][k] + q[b][k]);
        let (cost, p) = place(&s, verts[a], verts[b]);
        Item { cost, u, v, stamp: stamp[a].wrapping_add(stamp[b]), p }
    };
    let mut heap: BinaryHeap<Item> = faces
        .iter()
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
        .filter(|e| e.0 < e.1 && !lock[e.0 as usize] && !lock[e.1 as usize]) // closed and oriented: every edge appears once in each direction
        .map(|(u, v)| score(u, v, &q, verts, &stamp))
        .collect();
    let mut live = faces.len();
    let (mut ru, mut rv): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let ring = |x: u32, fans: &[Vec<u32>], faces: &[[u32; 3]], out: &mut Vec<u32>| {
        out.clear();
        for f in &fans[x as usize] {
            for k in faces[*f as usize] {
                if k != x && !out.contains(&k) {
                    out.push(k);
                }
            }
        }
    };
    while live > goal {
        let Some(it) = heap.pop() else { break };
        let (u, v) = (it.u as usize, it.v as usize);
        if dead_v[u] || dead_v[v] || stamp[u].wrapping_add(stamp[v]) != it.stamp {
            continue;
        }
        ring(it.u, &fans, faces, &mut ru);
        ring(it.v, &fans, faces, &mut rv);
        let shared = ru.iter().filter(|k| rv.contains(k)).count();
        // link condition; the size limits keep small closed pieces from folding flat
        if shared != 2 || ru.len() + rv.len() < 8 || ru.len() + rv.len() > 28 {
            continue;
        }
        let turns = |x: usize, other: u32| {
            fans[x].iter().any(|f| {
                let t = faces[*f as usize];
                if t.contains(&other) {
                    return false;
                }
                let old = t.map(|k| verts[k as usize]);
                let new = t.map(|k| if k as usize == x { it.p } else { verts[k as usize] });
                let (a, b) = (cross(sub(old[1], old[0]), sub(old[2], old[0])), cross(sub(new[1], new[0]), sub(new[2], new[0])));
                let (la, lb) = (dot(a, a), dot(b, b));
                lb < 1e-8 || dot(a, b) < 0.5 * (la * lb).sqrt()
            })
        };
        if turns(u, it.v) || turns(v, it.u) {
            continue;
        }
        verts[u] = it.p;
        let qv = q[v];
        q[u].iter_mut().zip(&qv).for_each(|(x, y)| *x += y);
        dead_v[v] = true;
        for f in std::mem::take(&mut fans[v]) {
            let t = &mut faces[f as usize];
            if t.contains(&it.u) {
                dead_f[f as usize] = true;
                live -= 1;
            } else {
                t.iter_mut().filter(|k| **k == it.v).for_each(|k| *k = it.u);
                fans[u].push(f);
            }
        }
        for k in ru.iter().chain(&rv) {
            fans[*k as usize].retain(|f| !dead_f[*f as usize]);
        }
        fans[u].retain(|f| !dead_f[*f as usize]);
        stamp[u] = stamp[u].wrapping_add(1).wrapping_add(stamp[v]);
        ring(it.u, &fans, faces, &mut ru);
        for k in ru.iter().filter(|k| !lock[**k as usize]) {
            heap.push(score(it.u.min(*k), it.u.max(*k), &q, verts, &stamp));
        }
    }
    let mut map = vec![u32::MAX; n];
    let mut out_v = Vec::with_capacity(live / 2 + 2);
    let mut kept = Vec::with_capacity(live / 2 + 2);
    let mut out_f = Vec::with_capacity(live);
    for (t, dead) in faces.iter().zip(&dead_f) {
        if *dead {
            continue;
        }
        out_f.push(t.map(|k| {
            let k = k as usize;
            if map[k] == u32::MAX {
                map[k] = out_v.len() as u32;
                out_v.push(verts[k]);
                kept.push(k as u32);
            }
            map[k]
        }));
    }
    *verts = out_v;
    *faces = out_f;
    kept
}
