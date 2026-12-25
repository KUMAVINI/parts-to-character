// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 KUMAVINI
//! Image-to-3D geometry stage for Sculta.
//!
//! The caller (Character Studio) turns pictures into 2D maps: outline, front surface, back surface.
//! This crate does everything three-dimensional with them, then hands the mesh to `sculta-core`:
//! narrow-band field -> marching tetrahedra -> Taubin smoothing -> Sculta decimation and invariants ->
//! UV atlas -> texture baking from the input views -> export in Sculta's formats.
//!
//! The C ABI at the bottom is what `character-studio/engine.py` loads through ctypes.

pub mod atlas;
pub mod bake;
pub mod field;
pub mod organic;
pub mod pattern;
pub mod simplify;

use bake::{Camera, View};
use field::{Columns, Grid, Silhouette, P3};
use sculta_core::math::Vec3;
use sculta_core::{Material, MeshInvariants, PolyMesh, Texture};
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub struct Model {
    verts: Vec<P3>,
    faces: Vec<[u32; 3]>,
    normals: Vec<P3>,
    uvs: Vec<[[f32; 2]; 3]>,
    tex: Vec<u8>,
    tex_size: usize,
    info: serde_json::Value,
    out: Vec<u8>,
}

/// Y-up world to Sculta's Z-up, front = -Y (a rotation, so the winding stays).
fn to_sculta(p: P3) -> Vec3 {
    Vec3::new(f64::from(p[0]), -f64::from(p[2]), f64::from(p[1]))
}

fn poly(verts: &[P3], faces: &[[u32; 3]]) -> PolyMesh {
    let mut m = PolyMesh::new();
    m.verts = verts.iter().map(|v| to_sculta(*v)).collect();
    for t in faces {
        let l = m.alloc_lineage();
        m.faces.push(sculta_core::Face::new(t.iter().map(|i| *i as usize).collect::<Vec<_>>(), l, 0));
    }
    m
}

impl Model {
    fn set_mesh(&mut self, m: &PolyMesh) {
        self.verts = m.verts.iter().map(|v| [v.x as f32, v.z as f32, -v.y as f32]).collect();
        self.faces = m.faces.iter().map(|f| [f.verts[0] as u32, f.verts[1] as u32, f.verts[2] as u32]).collect();
        self.uvs = m
            .faces
            .iter()
            .filter(|f| f.uvs.len() == 3)
            .map(|f| [f.uvs[0], f.uvs[1], f.uvs[2]])
            .collect();
        self.normals = field::vertex_normals(&self.verts, &self.faces);
    }

    fn mesh(&self, texture_png: Option<Vec<u8>>, smooth_deg: f64) -> PolyMesh {
        let mut m = poly(&self.verts, &self.faces);
        m.smooth_angle_deg = Some(smooth_deg);
        if let Some(png) = texture_png {
            for (f, uv) in m.faces.iter_mut().zip(&self.uvs) {
                f.uvs = uv.to_vec();
            }
            m.materials = vec![Material {
                name: "image".into(),
                color: [1.0; 4],
                roughness: 0.85,
                base_color_tex: Some(Texture {
                    name: "base_color".into(),
                    mime: "image/png",
                    data: png.into(),
                    sampler: [9729, 9987, 33071, 33071],
                }),
                ..Material::default()
            }];
        }
        m
    }
}

pub struct SculptOptions {
    pub sigma: f32,
    pub smooth_iters: usize,
    pub target_faces: usize,
    pub keep: f32,
    pub unwrap: bool,
}

pub fn sculpt(g: &Grid, cols: &Columns<'_>, sils: &[Silhouette<'_>], o: &SculptOptions) -> Result<Model, String> {
    finish(g, || field::build(g, cols, sils, o.sigma), o)
}

/// Field -> closed, smoothed, decimated mesh with Sculta's checks.
fn finish(g: &Grid, make: impl FnOnce() -> Vec<f32>, o: &SculptOptions) -> Result<Model, String> {
    let clock = std::time::Instant::now();
    let mut steps = serde_json::Map::new();
    let mut last = 0.0;
    let mut lap = |name: &str| {
        let t = clock.elapsed().as_secs_f64();
        steps.insert(name.into(), serde_json::json!(((t - last) * 1000.0).round()));
        last = t;
    };
    let mut f = make();
    let pieces = field::clean(g, &mut f, o.keep);
    lap("field_ms");
    let (mut verts, mut faces) = field::extract(g, &f);
    if faces.is_empty() {
        return Err("nothing solid is left: check that the image shows the whole subject".into());
    }
    drop(f);
    let raw = faces.len();
    field::taubin(&mut verts, &faces, o.smooth_iters);
    lap("extract_ms");
    // in voxel units: the quadric tolerances of both passes are absolute
    verts.iter_mut().for_each(|v| *v = v.map(|x| x / g.s));
    simplify::simplify(&mut verts, &mut faces, o.target_faces * 5 / 4);
    lap("simplify_ms");
    let mut m = poly(&verts, &faces);
    if faces.len() > o.target_faces {
        m = sculta_core::ops::decimate_mesh(&m, 1.0, Some(o.target_faces), 1)?;
    }
    m.scale(Vec3::new(f64::from(g.s), f64::from(g.s), f64::from(g.s)));
    lap("decimate_ms");
    let inv = MeshInvariants::compute(&m);
    let mut model = Model {
        verts: Vec::new(),
        faces: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        tex: Vec::new(),
        tex_size: 0,
        info: serde_json::Value::Null,
        out: Vec::new(),
    };
    model.set_mesh(&m);
    let mut charts = 0;
    if o.unwrap {
        (model.uvs, charts) = atlas::unwrap(&model.verts, &model.faces, 2048);
    }
    lap("unwrap_ms");
    model.info = serde_json::json!({
        "verts": inv.verts, "faces": inv.faces, "raw_faces": raw, "watertight": inv.watertight,
        "non_manifold_edges": inv.non_manifold_edges, "non_manifold_verts": inv.non_manifold_verts,
        "genus": inv.genus, "pieces": inv.components, "kept_pieces": pieces, "volume_m3": inv.volume,
        "size_m": [inv.size[0], inv.size[2], inv.size[1]], "charts": charts, "timing": steps,
    });
    Ok(model)
}

// ------------------------------------------------------------------------------------- C ABI

#[repr(C)]
pub struct CGrid {
    nx: u32,
    ny: u32,
    nz: u32,
    s: f32,
    org: [f32; 3],
    sigma: f32,
    smooth_iters: u32,
    target_faces: u32,
    keep: f32,
    unwrap: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCamera {
    yaw: f32,
    pitch: f32,
    w: u32,
    h: u32,
    scale: f32,
    cx: f32,
    foot_v: f32,
}

impl CCamera {
    fn get(self) -> Camera {
        Camera {
            yaw: self.yaw,
            pitch: self.pitch,
            w: self.w as usize,
            h: self.h as usize,
            scale: self.scale,
            cx: self.cx,
            foot_v: self.foot_v,
        }
    }
}

#[repr(C)]
pub struct CSilhouette {
    cam: CCamera,
    dist: *const f32,
}

#[repr(C)]
pub struct CView {
    cam: CCamera,
    weight: f32,
    tolerance: f32,
    rgb: *const f32,
    low: *const f32,
    alpha: *const f32,
}

/// # Safety
/// `p` must be valid for reads of `n` values, or `n` must be 0.
unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 || p.is_null() {
        return &[];
    }
    // SAFETY: guaranteed by the caller.
    unsafe { std::slice::from_raw_parts(p, n) }
}

/// Copies `msg` (cut to fit, NUL terminated) into the caller's buffer.
///
/// # Safety
/// `err` must be valid for writes of `cap` bytes, or null.
unsafe fn report(err: *mut u8, cap: usize, msg: &str) {
    if err.is_null() || cap == 0 {
        return;
    }
    let n = msg.len().min(cap - 1);
    // SAFETY: guaranteed by the caller; n < cap.
    let out = unsafe { std::slice::from_raw_parts_mut(err, cap) };
    out[..n].copy_from_slice(&msg.as_bytes()[..n]);
    out[n] = 0;
}

#[no_mangle]
pub extern "C" fn si_version() -> u32 {
    4
}

/// Draw a pattern (see `pattern::draw`) into `out` (`w * h * 3` bytes). Returns 0 on success.
///
/// # Safety
/// `p` holds `3 * nv * nu` values, `base` 3, `layers` `n * 11`; `out` is writable for `w * h * 3` bytes.
#[no_mangle]
pub unsafe extern "C" fn si_pattern(p: *const f32, nv: usize, nu: usize, w: usize, h: usize, pad: f32, base: *const f32, layers: *const f32, n: usize, out: *mut u8) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if nv < 2 || nu < 3 || w < 2 || h < 2 {
            return 2;
        }
        // SAFETY: the function contract.
        let (p, b, l) = unsafe { (slice(p, nv * nu * 3), slice(base, 3), slice(layers, n * pattern::STRIDE)) };
        let pts: Vec<P3> = p.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let px = pattern::draw(&pts, nv, nu, w, h, pad, [b[0], b[1], b[2]], l);
        // SAFETY: the function contract.
        unsafe { std::slice::from_raw_parts_mut(out, px.len()) }.copy_from_slice(&px);
        0
    }))
    .unwrap_or(1)
}

/// Build a model from `n` clay primitives (`organic::STRIDE` floats each). Null on failure, reason in `err`.
///
/// # Safety
/// `g` must point to a `CGrid`, `prims` to `n * 24` values, `err` to `err_cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn si_organic(g: *const CGrid, prims: *const f32, n: usize, err: *mut u8, err_cap: usize) -> *mut Model {
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the function contract.
        let (c, v) = unsafe { (&*g, slice(prims, n * organic::STRIDE)) };
        let grid = Grid { nx: c.nx as usize, ny: c.ny as usize, nz: c.nz as usize, s: c.s, org: c.org };
        if grid.nx < 4 || grid.ny < 4 || grid.nz < 4 || grid.nx * grid.ny * grid.nz >= u32::MAX as usize {
            return Err("bad grid size".to_string());
        }
        let list = organic::parse(v)?;
        let o = SculptOptions {
            sigma: 0.0,
            smooth_iters: c.smooth_iters as usize,
            target_faces: c.target_faces as usize,
            keep: c.keep,
            unwrap: c.unwrap != 0,
        };
        finish(&grid, || organic::build(&grid, &list), &o)
    }))
    .unwrap_or_else(|_| Err("internal error in sculta-image".into()));
    match res {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(e) => {
            // SAFETY: the function contract.
            unsafe { report(err, err_cap, &e) };
            std::ptr::null_mut()
        }
    }
}

/// Build a model. Returns null on failure, with the reason in `err`.
///
/// # Safety
/// `g` must point to a `CGrid`; `outline`, `mid`, `front` and `back` (see `Columns`) to `nx * ny` values each; `sils` to
/// `n_sils` entries whose `dist` holds `w * h` values; `err` to `err_cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn si_sculpt(
    g: *const CGrid,
    outline: *const f32,
    mid: *const f32,
    front: *const f32,
    back: *const f32,
    sils: *const CSilhouette,
    n_sils: usize,
    err: *mut u8,
    err_cap: usize,
) -> *mut Model {
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the function contract.
        let c = unsafe { &*g };
        let grid = Grid { nx: c.nx as usize, ny: c.ny as usize, nz: c.nz as usize, s: c.s, org: c.org };
        if grid.nx < 4 || grid.ny < 4 || grid.nz < 4 || grid.nx * grid.ny * grid.nz >= u32::MAX as usize {
            return Err("bad grid size".to_string());
        }
        let n = grid.nx * grid.ny;
        // SAFETY: the function contract.
        let (o, m, f, b) = unsafe { (slice(outline, n), slice(mid, n), slice(front, n), slice(back, n)) };
        // SAFETY: the function contract.
        let views: Vec<Silhouette<'_>> = unsafe { slice(sils, n_sils) }
            .iter()
            .map(|s| Silhouette {
                yaw: s.cam.yaw,
                w: s.cam.w as usize,
                h: s.cam.h as usize,
                scale: s.cam.scale,
                cx: s.cam.cx,
                foot_v: s.cam.foot_v,
                // SAFETY: the function contract.
                dist: unsafe { slice(s.dist, (s.cam.w * s.cam.h) as usize) },
            })
            .collect();
        sculpt(
            &grid,
            &Columns { outline: o, mid: m, front: f, back: b },
            &views,
            &SculptOptions {
                sigma: c.sigma,
                smooth_iters: c.smooth_iters as usize,
                target_faces: c.target_faces as usize,
                keep: c.keep,
                unwrap: c.unwrap != 0,
            },
        )
    }));
    match res {
        Ok(Ok(m)) => Box::into_raw(Box::new(m)),
        Ok(Err(e)) => {
            // SAFETY: the function contract.
            unsafe { report(err, err_cap, &e) };
            std::ptr::null_mut()
        }
        Err(_) => {
            // SAFETY: the function contract.
            unsafe { report(err, err_cap, "internal error in sculta-image") };
            std::ptr::null_mut()
        }
    }
}

/// Wrap an existing triangle mesh (no checks), to render it with the same renderer. `uv` holds
/// three corners per face and `tex` a square RGB texture; both may be null.
///
/// # Safety
/// `verts` and `normals` hold `3 * nv` values, `faces` `3 * nf`, `uv` `6 * nf`, `tex` `3 * size * size`.
#[no_mangle]
pub unsafe extern "C" fn si_mesh(
    verts: *const f32,
    normals: *const f32,
    nv: usize,
    faces: *const u32,
    uv: *const f32,
    nf: usize,
    tex: *const u8,
    size: u32,
) -> *mut Model {
    let tri = |a: &[f32]| -> Vec<P3> { a.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect() };
    let px = (size * size * 3) as usize;
    // SAFETY: the function contract.
    let (v, n, f) = unsafe { (slice(verts, nv * 3), slice(normals, nv * 3), slice(faces, nf * 3)) };
    // SAFETY: the function contract.
    let (u, t) = unsafe { (if uv.is_null() { &[] } else { slice(uv, nf * 6) }, slice(tex, px)) };
    Box::into_raw(Box::new(Model {
        verts: tri(v),
        faces: f.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
        normals: tri(n),
        uvs: u.chunks_exact(6).map(|c| [[c[0], c[1]], [c[2], c[3]], [c[4], c[5]]]).collect(),
        tex_size: if t.is_empty() { 0 } else { size as usize },
        tex: t.to_vec(),
        info: serde_json::json!({}),
        out: Vec::new(),
    }))
}

/// Bake `n` views into the model's texture. Returns 0 on success.
///
/// # Safety
/// `m` must come from `si_sculpt`; every view's `rgb` and `low` must hold `3 * w * h` values and
/// `alpha` `w * h`.
#[no_mangle]
pub unsafe extern "C" fn si_bake(m: *mut Model, views: *const CView, n: usize, size: u32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the function contract.
        let m = unsafe { &mut *m };
        if m.uvs.len() != m.faces.len() {
            return 2;
        }
        // SAFETY: the function contract.
        let vs: Vec<View<'_>> = unsafe { slice(views, n) }
            .iter()
            .map(|v| {
                let px = (v.cam.w * v.cam.h) as usize;
                // SAFETY: the function contract.
                let (rgb, low, alpha) = unsafe { (slice(v.rgb, px * 3), slice(v.low, px * 3), slice(v.alpha, px)) };
                View { cam: v.cam.get(), weight: v.weight, tolerance: v.tolerance, rgb, low, alpha }
            })
            .collect();
        m.tex = bake::bake(&m.verts, &m.faces, &m.normals, &m.uvs, &vs, size as usize);
        m.tex_size = size as usize;
        0
    }))
    .unwrap_or(1)
}

/// Render RGBA into `out` (`w * h * 4` bytes). `textured` = 0 gives clay. Returns 0 on success.
///
/// # Safety
/// `m` must come from `si_sculpt`; `out` must be valid for `w * h * 4` bytes.
#[no_mangle]
pub unsafe extern "C" fn si_render(m: *const Model, cam: *const CCamera, textured: u32, shade: f32, out: *mut u8) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the function contract.
        let (m, cam) = unsafe { (&*m, (*cam).get()) };
        let tex = (textured != 0 && m.tex_size > 0).then_some((m.tex.as_slice(), m.tex_size));
        let px = bake::render(&cam, &m.verts, &m.faces, &m.normals, &m.uvs, tex, shade);
        // SAFETY: the function contract.
        unsafe { std::slice::from_raw_parts_mut(out, px.len()) }.copy_from_slice(&px);
        0
    }))
    .unwrap_or(1)
}

/// What to put into the model's output buffer: `info`, `verts`, `faces`, `uvs`, `texture` (raw
/// arrays), or a file: `glb` (with `png` as its texture if given), `stl`, `obj`, `3mf`, `step`.
/// Returns the size in bytes, or -1 (the buffer then holds the message).
///
/// # Safety
/// `m` must come from `si_sculpt`, `what` be NUL terminated, `png` hold `png_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn si_get(m: *mut Model, what: *const c_char, png: *const u8, png_len: usize, smooth_deg: f64) -> i64 {
    // SAFETY: the function contract.
    let (m, what, png) = unsafe { (&mut *m, CStr::from_ptr(what).to_string_lossy(), slice(png, png_len)) };
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        Ok(match &*what {
            "info" => m.info.to_string().into_bytes(),
            "verts" => m.verts.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(),
            "faces" => m.faces.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(),
            "uvs" => m.uvs.iter().flatten().flatten().flat_map(|x| x.to_le_bytes()).collect(),
            "texture" => m.tex.clone(),
            "glb" => {
                let tex = (!png.is_empty()).then(|| png.to_vec());
                sculta_core::export::write_glb_bytes(&m.mesh(tex, smooth_deg), true)?
            }
            ext => sculta_core::export::export_mesh_bytes(&m.mesh(None, smooth_deg), ext)?,
        })
    }))
    .unwrap_or_else(|_| Err("internal error in sculta-image".into()));
    match res {
        Ok(b) => {
            m.out = b;
            m.out.len() as i64
        }
        Err(e) => {
            m.out = e.into_bytes();
            -1
        }
    }
}

/// The output buffer of the last `si_get`; `len` receives its size.
///
/// # Safety
/// `m` must come from `si_sculpt`; `len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn si_out(m: *const Model, len: *mut usize) -> *const u8 {
    // SAFETY: the function contract.
    let m = unsafe { &*m };
    // SAFETY: the function contract.
    unsafe { *len = m.out.len() };
    m.out.as_ptr()
}

/// # Safety
/// `m` must come from `si_sculpt` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn si_free(m: *mut Model) {
    if !m.is_null() {
        // SAFETY: the function contract.
        drop(unsafe { Box::from_raw(m) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ball from its two height maps must come out closed, round and the right size.
    #[test]
    fn ball_is_watertight_and_round() {
        ball(48);
        ball(150); // large enough to be simplified block by block
    }

    fn ball(n: usize) {
        let (s, r) = (1.2 / n as f32, 0.45f32);
        let org = [-(n as f32 - 1.0) / 2.0 * s; 3];
        let g = Grid { nx: n, ny: n, nz: n, s, org };
        let (mut o, mut h2, mid) = (vec![0f32; n * n], vec![0f32; n * n], vec![0f32; n * n]);
        for iy in 0..n {
            for ix in 0..n {
                let (x, y) = (org[0] + ix as f32 * s, org[1] + iy as f32 * s);
                let i = iy * n + ix;
                (o[i], h2[i]) = (r - x.hypot(y), r * r - x * x - y * y);
            }
        }
        let opts = SculptOptions { sigma: 0.7, smooth_iters: 6, target_faces: 3000, keep: 0.01, unwrap: true };
        let m = sculpt(&g, &Columns { outline: &o, mid: &mid, front: &h2, back: &h2 }, &[], &opts).expect("sculpt");
        assert_eq!(m.info["watertight"], true);
        assert_eq!(m.info["genus"], 0);
        assert_eq!(m.uvs.len(), m.faces.len());
        let vol = m.info["volume_m3"].as_f64().expect("volume");
        let want = 4.0 / 3.0 * std::f64::consts::PI * f64::from(r).powi(3);
        assert!((vol / want - 1.0).abs() < 0.06, "volume {vol} vs {want}");
        for (v, n) in m.verts.iter().zip(&m.normals) {
            assert!(field::dot(*v, *n) > 0.0, "normals point outwards");
        }
    }
}
