# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Character Studio local server: any image -> cutout -> depth and normals -> a smooth textured model
(sculpt.py, Rust engine), or a model built from blocks (blocks.py).

Run:  .venv\\Scripts\\python.exe server.py   then open http://127.0.0.1:8770/
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import threading
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
OUTPUT = Path(os.environ.get("STUDIO_OUTPUT") or HERE / "output")
SCULTA = HERE.parent
EDITOR = all((SCULTA / part).is_dir() for part in ("voxel-studio", "lib", "wasm"))       # Sculta's voxel editor
os.environ.setdefault("U2NET_HOME", str(MODELS / "u2net"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

import engines
from blocks import BlockParams, align_to_frame, block_mesh, build_blocks, from_editor, to_editor
from body import IMG_H, IMG_W, VIEW_YAW, Body, BodyParams, Frame

OUTPUT.mkdir(parents=True, exist_ok=True)
GPU = threading.Lock()
VIEWS = tuple(VIEW_YAW)                 # front, front3q, side, back3q, back
state: dict = {**{v: {} for v in VIEWS}, "volume": None, "body": None, "body_depth": None,
               "model": None, "model_stats": None, "step": ""}


# ------------------------------------------------------------------ utils
def to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def depth_preview(depth: np.ndarray, alpha: np.ndarray) -> Image.Image:
    m = alpha > 127
    d = depth.copy()
    if m.any():
        lo, hi = np.percentile(d[m], 1), np.percentile(d[m], 99)
        d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    return Image.fromarray((np.where(m, d, 0) * 255).astype(np.uint8))


def glb_response(name: str):
    path = OUTPUT / name
    if not path.exists():
        raise HTTPException(404, f"No {name} yet")
    return FileResponse(path, media_type="model/gltf-binary", headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------- models
class _Torch:
    """PyTorch on first use: the server starts faster, and a computer without it can still open the page."""

    def __getattr__(self, name):
        import torch as t
        return getattr(t, name)


torch = _Torch()


def device() -> str:
    """cuda where there is one, else the CPU (slow, but it works)."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def half():
    return torch.float16 if device() == "cuda" else torch.float32


def offload(pipe):
    if device() == "cuda":
        pipe.enable_model_cpu_offload()


class Models:
    def __init__(self):
        self._sd = self._sdi = self._depth = self._rembg = self._normal = None

    def release(self):
        """Give the graphics memory back (the local vision model needs nearly all of it)."""
        with GPU:
            self._sd = self._sdi = self._depth = self._normal = None
            import gc
            import sys
            gc.collect()
            if "torch" in sys.modules and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def sd(self):
        """SDXL (Animagine XL 4.0) + a depth ControlNet fed with the reference body's depth."""
        if self._sd is None:
            if not (MODELS / "animagine-xl-4.0" / "model_index.json").exists():
                raise RuntimeError("그림 생성 모델이 없어요. download_models.py --all 을 실행해 주세요.")
            from diffusers import (AutoencoderKL, ControlNetModel, EulerAncestralDiscreteScheduler,
                                   StableDiffusionXLControlNetPipeline)
            t = time.time()
            cn = ControlNetModel.from_pretrained(MODELS / "controlnet-depth-sdxl", torch_dtype=half())
            vae = AutoencoderKL.from_pretrained(MODELS / "sdxl-vae-fp16-fix", torch_dtype=half())
            pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                MODELS / "animagine-xl-4.0", controlnet=cn, vae=vae, torch_dtype=half())
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
            offload(pipe)
            self._sd = pipe
            print(f"[models] SDXL + depth ControlNet ready in {time.time() - t:.1f}s", flush=True)
        return self._sd

    def sd_inpaint(self):
        """The same SDXL + depth ControlNet weights as an inpainting pipeline (no extra download)."""
        if self._sdi is None:
            from diffusers import StableDiffusionXLControlNetInpaintPipeline
            pipe = self.sd()
            self._sdi = StableDiffusionXLControlNetInpaintPipeline(**pipe.components)
            offload(self._sdi)
        return self._sdi

    def depth(self):
        if self._depth is None:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            path = MODELS / "depth-anything-v2-large"
            proc = AutoImageProcessor.from_pretrained(path)
            model = AutoModelForDepthEstimation.from_pretrained(path, torch_dtype=half()).to(device()).eval()
            self._depth = (proc, model)
        return self._depth

    def normal(self):
        """Lotus-D normal estimator; kept on the CPU between uses to leave VRAM to SDXL."""
        if self._normal is None:
            from normals import LotusNormal
            self._normal = LotusNormal(device=device()).to("cpu")
        return self._normal

    def rembg(self, name="isnet-anime"):
        if self._rembg is None:
            self._rembg = {}
        if name not in self._rembg:
            from rembg import new_session
            self._rembg[name] = new_session(name, providers=["CPUExecutionProvider"])
        return self._rembg[name]

    def masks(self, rgb: Image.Image) -> list[np.ndarray]:
        """Foreground maps of the anime net and of the general one (animals, objects, photos)."""
        out = []
        for name in ("isnet-anime", "isnet-general-use"):
            try:
                out.append(np.asarray(self.rembg(name).predict(rgb)[0].convert("L").resize(rgb.size)))
            except Exception as err:                    # not downloaded and offline
                print(f"[cutout] {name}: {err}", flush=True)
        if not out:
            raise ValueError("배경 제거 모델이 없어요. download_models.py를 먼저 실행해 주세요.")
        return out


models = Models()


def estimate_depth(rgb: Image.Image) -> np.ndarray:
    proc, model = models.depth()
    inputs = proc(images=rgb, return_tensors="pt").to(device(), half())
    with torch.no_grad():
        pred = model(**inputs).predicted_depth                  # relative disparity, bigger = closer
    pred = torch.nn.functional.interpolate(pred[:, None].float(), size=rgb.size[::-1], mode="bicubic",
                                           align_corners=False)[0, 0]
    return pred.cpu().numpy().astype(np.float32)


def estimate_normal(rgb: Image.Image) -> np.ndarray:
    """(H, W, 3) normals in the camera frame (x right, y up, z toward the viewer)."""
    from normals import to_camera
    with GPU:
        m = models.normal().to(device())
        try:
            n = m(rgb)
        finally:
            m.to("cpu")
            if device() == "cuda":
                torch.cuda.empty_cache()
    return to_camera(n).astype(np.float32)


def process_view(view: str, img: Image.Image, aligned: bool = True) -> dict:
    """Background removal + depth estimation, stored in state[view].
    aligned=False (uploads): the cutout is fitted onto the body's camera frame afterwards."""
    from rembg import remove
    img = img.convert("RGB")
    cut = remove(img, session=models.rembg(), post_process_mask=True).convert("RGBA")
    with GPU:
        depth = estimate_depth(img)
    rgba = np.asarray(cut)
    if not aligned:
        rgba, depth = align_to_frame(rgba, depth, get_body())
        cut = Image.fromarray(rgba, "RGBA")
        img = Image.new("RGB", cut.size, (255, 255, 255))
        img.paste(cut, mask=cut.split()[3])
    normal = estimate_normal(img)
    state[view] = {"image": img, "cutout": cut, "rgba": rgba, "depth": depth, "normal": normal}
    drop_src(view)
    img.save(OUTPUT / f"{view}.png")
    cut.save(OUTPUT / f"{view}_cutout.png")
    np.save(OUTPUT / f"{view}_depth.npy", depth)
    np.save(OUTPUT / f"{view}_normal.npy", normal.astype(np.float16))
    prev = depth_preview(depth, rgba[..., 3])
    return {"view": view, "image": to_b64(img), "cutout": to_b64(cut), "depth": to_b64(prev)}


def drop_src(view: str):
    for x in ("_src.png", "_src.npz"):
        (OUTPUT / f"{view}{x}").unlink(missing_ok=True)


def take_view(view: str, rgba: np.ndarray, pic: Image.Image) -> dict:
    """A view from intake.py, kept at its own size and proportions for sculpt.py ("src") and fitted
    onto the body's camera for the block builder."""
    with GPU:
        depth = estimate_depth(pic)
    normal = estimate_normal(pic)
    src = {"rgba": rgba, "depth": depth, "normal": normal}
    al, ad = align_to_frame(rgba, depth, get_body())
    cut = Image.fromarray(al, "RGBA")
    img = Image.new("RGB", cut.size, (255, 255, 255))
    img.paste(cut, mask=cut.split()[3])
    state[view] = {"image": img, "cutout": cut, "rgba": al, "depth": ad, "normal": None, "src": src}
    img.save(OUTPUT / f"{view}.png"); cut.save(OUTPUT / f"{view}_cutout.png")
    np.save(OUTPUT / f"{view}_depth.npy", ad)
    (OUTPUT / f"{view}_normal.npy").unlink(missing_ok=True)
    Image.fromarray(rgba, "RGBA").save(OUTPUT / f"{view}_src.png")
    np.savez(OUTPUT / f"{view}_src.npz", depth=depth, normal=normal.astype(np.float16))
    return view_json(view)


def view_json(view: str) -> dict:
    v = state[view]
    s = v.get("src")
    if s:
        cut = Image.fromarray(s["rgba"], "RGBA")
        img = Image.new("RGB", cut.size, (255, 255, 255)); img.paste(cut, mask=cut.split()[3])
        return {"view": view, "image": to_b64(img), "cutout": to_b64(cut),
                "depth": to_b64(depth_preview(s["depth"], s["rgba"][..., 3]))}
    return {"view": view, "image": to_b64(v["image"]), "cutout": to_b64(v["cutout"]),
            "depth": to_b64(depth_preview(v["depth"], v["rgba"][..., 3]))}


def block_views() -> dict:
    """The views on the body's frame, for blocks.py; a missing normal map is made now."""
    out = {}
    for v in VIEWS:
        s = state[v]
        if s:
            if s.get("normal") is None:
                s["normal"] = estimate_normal(s["image"])
                np.save(OUTPUT / f"{v}_normal.npy", s["normal"].astype(np.float16))
            out[v] = {k: s[k] for k in ("rgba", "depth", "normal")}
    return out


def restore_views():
    """Pick up the images of the last session (they are already on the body's frame)."""
    for view in VIEWS:
        paths = [OUTPUT / f"{view}{x}" for x in (".png", "_cutout.png", "_depth.npy")]
        if all(p.exists() for p in paths):
            try:
                img = Image.open(paths[0]).convert("RGB")
                cut = Image.open(paths[1]).convert("RGBA")
                npath = OUTPUT / f"{view}_normal.npy"
                normal = np.load(npath).astype(np.float32) if npath.exists() else None
                state[view] = {"image": img, "cutout": cut, "rgba": np.asarray(cut), "depth": np.load(paths[2]),
                               "normal": normal}
                sp, sn = OUTPUT / f"{view}_src.png", OUTPUT / f"{view}_src.npz"
                if sp.exists() and sn.exists():
                    z = np.load(sn)
                    state[view]["src"] = {"rgba": np.asarray(Image.open(sp).convert("RGBA")), "depth": z["depth"],
                                          "normal": z["normal"].astype(np.float32)}
            except Exception as err:
                print(f"[restore] {view}: {err}", flush=True)
    try:
        if (OUTPUT / "model.glb").exists():
            state["model_stats"] = json.loads((OUTPUT / "model.json").read_text("utf8"))
    except Exception as err:
        print(f"[restore] model: {err}", flush=True)


restore_views()


# -------------------------------------------------------------------- API
app = FastAPI(title="Character Studio")


@app.middleware("http")
async def own_page_only(request: Request, call_next):
    """Other web sites open in the same browser must not be able to install or start anything here."""
    host = request.headers.get("host", ""); origin = request.headers.get("origin")
    if host.rsplit(":", 1)[0] not in ("127.0.0.1", "localhost") or (origin and origin.split("://", 1)[-1] != host):
        return JSONResponse({"detail": "Only from this computer's own page"}, 403)
    return await call_next(request)


@app.exception_handler(RuntimeError)
async def runtime_error(request: Request, err: RuntimeError):
    if "out of memory" in str(err).lower():
        more = " 로컬 AI가 켜져 있어요. 먼저 정지해 주세요." if engines.ours() else ""
        return JSONResponse({"detail": "그래픽 메모리가 모자라요." + more}, 507)
    return JSONResponse({"detail": str(err)}, 500)

VIEW_TAGS = {
    "front": "full body, standing, a-pose, front view, looking at viewer, symmetrical, simple background, white background",
    "back": "full body, standing, a-pose, from behind, back view, facing away, simple background, white background",
    "side": "full body, standing, from side, profile, facing right, simple background, white background",
    "front3q": "full body, standing, a-pose, three-quarter view, facing right, simple background, white background",
    "back3q": "full body, standing, a-pose, from behind, three-quarter view, simple background, white background",
}
VIEW_NEG = {"front": "", "back": "looking at viewer, face, ", "side": "looking at viewer, front view, from behind, ",
            "front3q": "", "back3q": "looking at viewer, "}
# one image with every view side by side: the model draws the same character in all of them,
# which separate generations do not (one gave the back view shoulder-length hair)
# Front, side and back are all the block builder needs; three panels keep the full 1216 px height
# (five panels at 896 px gave visibly worse images).
SHEET_ORDER = ("front", "side", "back")
SHEET_H = IMG_H
SHEET_TAGS = ("character turnaround, multiple views, same character, full body, standing, a-pose, "
              "simple background, white background")
QUALITY = "masterpiece, high score, great score, absurdres"
# SDXL's CLIP encoders only read the first 77 tokens, so the terms that matter for 3D come first:
# hair blowing in the wind widens every silhouette and ruins the block carving.
NEGATIVE = ("floating hair, wind, hair blowing, flowing hair, multiple views, reference sheet, "
            "water, reflection, scenery, cast shadow, holding, cropped, out of frame, "
            "lowres, bad anatomy, bad hands, extra digits, worst quality, low quality, blurry, text, watermark")


# ---------------------------------------------------------------- reference body
def get_body() -> Body:
    if state["body"] is None:
        build_body(BodyParams())
    return state["body"]


def build_body(p: BodyParams) -> dict:
    t = time.time()
    body = Body(p)
    depth = body.depth_maps()
    body.mesh().export(OUTPUT / "body.glb")
    state["body"], state["body_depth"] = body, depth
    return {"info": body.info(), "seconds": round(time.time() - t, 1),
            "cond": {v: to_b64(depth[v]) for v in VIEWS}}


class BodyReq(BaseModel):
    height_m: float = 1.6
    arm_angle: float = 40.0
    leg_spread: float = 4.0


@app.post("/api/body")
def api_body(req: BodyReq):
    p = BodyParams(height_m=float(np.clip(req.height_m, 0.2, 3.0)),
                   arm_angle=float(np.clip(req.arm_angle, 0, 90)),
                   leg_spread=float(np.clip(req.leg_spread, 0, 30)))
    return build_body(p)


@app.get("/api/body")
def api_body_get():
    body = get_body()
    return {"info": body.info(), "cond": {v: to_b64(state["body_depth"][v]) for v in VIEWS}}


@app.get("/api/body.glb")
def body_glb():
    get_body()
    return glb_response("body.glb")


# ---------------------------------------------------------------- images
class GenReq(BaseModel):
    view: str = "front"
    prompt: str = "1girl, solo, silver hair, long hair, blue eyes, school uniform, pleated skirt, loafers"
    negative: str = ""
    seed: int = 1234
    steps: int = 28
    cfg: float = 5.0
    depth_strength: float = 0.6


@app.post("/api/generate")
def generate(req: GenReq):
    if req.view not in VIEWS:
        raise HTTPException(400, "view must be one of " + ", ".join(VIEWS))
    get_body()
    cond = state["body_depth"][req.view]
    prompt = f"{req.prompt}, {VIEW_TAGS[req.view]}, {QUALITY}"
    neg = VIEW_NEG[req.view] + (req.negative + ", " if req.negative else "") + NEGATIVE
    t = time.time()
    with GPU:
        pipe = models.sd()
        for name, text in (("prompt", prompt), ("negative", neg)):
            n = len(pipe.tokenizer(text).input_ids)
            if n > 77:
                print(f"[generate] {name} is {n} tokens; CLIP ignores everything after 77", flush=True)
        g = torch.Generator("cpu").manual_seed(req.seed)
        img = pipe(prompt=prompt, negative_prompt=neg, image=cond, width=cond.width, height=cond.height,
                   num_inference_steps=req.steps, guidance_scale=req.cfg,
                   controlnet_conditioning_scale=req.depth_strength, generator=g).images[0]
    out = process_view(req.view, img, aligned=True)
    out["seconds"] = round(time.time() - t, 1)
    return out


def sheet_layout(body: Body):
    """Panel widths (px) and the sheet frame: every panel uses the same px-per-metre scale."""
    fs = Frame(scale=0.86 * SHEET_H / body.H, cx=0, foot_v=SHEET_H * 0.95)
    widths = [int(np.ceil((body.view_width(VIEW_YAW[v]) * fs.scale + 56) / 32) * 32) for v in SHEET_ORDER]
    return fs, widths


class SheetReq(BaseModel):
    prompt: str = GenReq.model_fields["prompt"].default
    negative: str = ""
    seed: int = 1234
    steps: int = 28
    cfg: float = 5.0
    depth_strength: float = 0.6


@app.post("/api/generate_sheet")
def generate_sheet(req: SheetReq):
    """All five views in one generated image, then cut apart onto the body's frame."""
    body = get_body()
    fs, widths = sheet_layout(body)
    W = sum(widths)
    cond = Image.new("RGB", (W, SHEET_H))
    x0 = 0
    for v, w in zip(SHEET_ORDER, widths):
        f = Frame(scale=fs.scale, cx=w / 2, foot_v=fs.foot_v)
        cond.paste(body.depth_image(VIEW_YAW[v], frame=f, size=(w, SHEET_H)), (x0, 0))
        x0 += w
    cond.save(OUTPUT / "sheet_cond.png")
    prompt = f"{req.prompt}, {SHEET_TAGS}, {QUALITY}"
    neg = (req.negative + ", " if req.negative else "") + NEGATIVE.replace("multiple views, reference sheet, ", "")
    t = time.time()
    with GPU:
        pipe = models.sd()
        g = torch.Generator("cpu").manual_seed(req.seed)
        sheet = pipe(prompt=prompt, negative_prompt=neg, image=cond, width=W, height=SHEET_H,
                     num_inference_steps=req.steps, guidance_scale=req.cfg,
                     controlnet_conditioning_scale=req.depth_strength, generator=g).images[0]
    sheet.save(OUTPUT / "sheet.png")
    import paint
    paint.clear_saved(OUTPUT)                           # painted for the previous character
    gen_s = time.time() - t
    k = IMG_H / SHEET_H
    out, x0 = [], 0
    for v, w in zip(SHEET_ORDER, widths):
        panel = sheet.crop((x0, 0, x0 + w, SHEET_H)).resize((round(w * k), IMG_H), Image.LANCZOS)
        x0 += w
        canvas = Image.new("RGB", (IMG_W, IMG_H), (255, 255, 255))
        canvas.paste(panel, (round(IMG_W / 2 - panel.width / 2), 0))
        out.append(process_view(v, canvas, aligned=True))
    cleared = [v for v in VIEWS if v not in SHEET_ORDER and state[v]]
    for v in cleared:                                   # from an earlier character: would not match
        clear_view(v)
    return {"views": out, "cleared": cleared, "sheet": to_b64(sheet), "seconds": round(time.time() - t, 1),
            "generate_seconds": round(gen_s, 1)}


@app.post("/api/upload/{view}")
async def upload(view: str, file: UploadFile = File(...)):
    if view not in VIEWS:
        raise HTTPException(400, "view must be one of " + ", ".join(VIEWS))
    try:
        img = Image.open(io.BytesIO(await file.read()))
        img.load()
    except Exception:
        raise HTTPException(400, "Not an image file")
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        img = Image.new("RGB", img.size, (255, 255, 255))
        img.paste(rgba, mask=rgba.split()[3])
    try:
        return process_view(view, img, aligned=False)
    except ValueError as err:
        raise HTTPException(400, str(err))


@app.get("/api/view/{view}")
def get_view(view: str):
    v = state.get(view) or {}
    if not v:
        raise HTTPException(404, "empty")
    return view_json(view)


@app.delete("/api/view/{view}")
def clear_view(view: str):
    state[view] = {}
    for x in (".png", "_cutout.png", "_depth.npy", "_normal.npy", "_src.png", "_src.npz"):
        (OUTPUT / f"{view}{x}").unlink(missing_ok=True)
    return {"ok": True}


# ---------------------------------------------------------------- any image -> smooth model
WORK = threading.Lock()                 # one build at a time
FORMATS = {"glb": "model/gltf-binary", "stl": "model/stl", "obj": "text/plain", "3mf": "model/3mf", "step": "model/step"}


class SculptReq(BaseModel):
    detail: int = 448
    faces: int = 120000
    texture: int = 2048
    height_m: float = 1.6
    depth: float = 1.0
    relief: float = 1.0
    smooth: float = 0.8
    use_body: bool = True
    use_side: bool = True
    side_color: bool = True


def sculpt_params(req: SculptReq):
    from sculpt import SculptParams
    lim = {"detail": (64, 640), "faces": (500, 190000), "texture": (256, 4096), "height_m": (0.02, 20),
           "depth": (0.2, 3), "relief": (0, 3), "smooth": (0, 3)}
    v = req.model_dump()
    for k, (lo, hi) in lim.items():
        v[k] = type(v[k])(min(max(v[k], lo), hi))
    return SculptParams(**v)


def run_sculpt(req: SculptReq) -> dict:
    import engine
    import sculpt
    if not engine.available():
        raise HTTPException(503, "Rust 엔진이 아직 없어요. character-studio\\build_engine.bat 을 한 번 실행해 주세요.")
    if not state["front"]:
        raise HTTPException(400, "먼저 이미지를 넣어 주세요.")
    state["step"] = "3D로 만드는 중…"
    t = time.time()
    views = {v: state[v].get("src") or {k: state[v].get(k) for k in ("rgba", "depth", "normal")}
             for v in ("front", "side", "back") if state[v]}
    try:
        model, stats = sculpt.sculpt(views, sculpt_params(req), get_body() if req.use_body else None)
    except (ValueError, RuntimeError) as err:
        raise HTTPException(400, str(err))
    finally:
        state["step"] = ""
    (OUTPUT / "model.glb").write_bytes(model.export("glb"))
    stats["seconds"] = round(time.time() - t, 1)
    (OUTPUT / "model.json").write_text(json.dumps(stats), "utf8")
    state["model"], state["model_stats"] = model, stats
    return stats


@app.post("/api/sculpt")
def api_sculpt(req: SculptReq):
    with WORK:
        return run_sculpt(req)


def keep_previous():
    """The images about to be replaced stay in output/previous until the next replacement."""
    old = [p for v in VIEWS for p in OUTPUT.glob(f"{v}*") if p.is_file()]
    if old:
        prev = OUTPUT / "previous"
        shutil.rmtree(prev, ignore_errors=True)
        prev.mkdir()
        for p in old:
            shutil.copy2(p, prev / p.name)


@app.post("/api/auto")
def api_auto(files: list[UploadFile] = File(...), options: str = Form("{}")):
    """The whole way: one picture of anything (or a turnaround sheet, or one picture per view)."""
    import intake
    try:
        req = SculptReq(**json.loads(options))
    except (ValueError, TypeError):
        raise HTTPException(400, "Bad options")
    try:
        images = [Image.open(io.BytesIO(f.file.read())) for f in files[:5]]
        for im in images:
            im.load()
    except Exception:
        raise HTTPException(400, "이미지 파일이 아니에요.")
    with WORK:
        t = time.time()
        try:
            state["step"] = "배경을 지우는 중…"
            found, how = intake.views_from(images, models.masks)        # before anything is replaced
            keep_previous()
            for v in VIEWS:
                clear_view(v)
            import paint
            paint.clear_saved(OUTPUT)
            out = []
            for i, (v, (rgba, pic)) in enumerate(found.items()):
                state["step"] = f"깊이와 표면 방향을 읽는 중… ({i + 1}/{len(found)})"
                out.append(take_view(v, rgba, pic))
            stats = run_sculpt(req)
        except ValueError as err:
            raise HTTPException(400, str(err))
        finally:
            state["step"] = ""
        return {"views": out, "cutout": how, "stats": stats, "seconds": round(time.time() - t, 1)}


@app.get("/api/progress")
def progress():
    return {"step": state["step"]}


@app.get("/api/model.{ext}")
def model_file(ext: str):
    if ext not in FORMATS:
        raise HTTPException(404, "Unknown format")
    if ext == "glb":
        return glb_response("model.glb")
    if state["model"] is None:                          # after a restart only the GLB is on disk
        st = state["model_stats"]
        if not st:
            raise HTTPException(404, "먼저 모델을 만들어 주세요.")
        with WORK:
            run_sculpt(SculptReq(**st["params"]))
    try:
        data = state["model"].export(ext)
    except ValueError as err:
        raise HTTPException(400, str(err))
    return Response(data, media_type=FORMATS[ext], headers={
        "Content-Disposition": f'attachment; filename="model.{ext}"', "Cache-Control": "no-store"})


# ---------------------------------------------------------------- blocks
class BlockReq(BaseModel):
    resolution: int = 512
    palette: int = 0
    max_offset: float = 0.12
    coverage: float = 0.4
    use_depth: bool = True
    use_side: bool = False
    back_silhouette: bool = False
    smooth: float = 0.6
    min_thickness: float = 0.04
    depth_free: float = 0.02
    use_normals: bool = True
    use_body: bool = True
    round: bool = True
    regions: list[dict] = []
    side_color: bool = False
    use_paint: bool = True          # reuse the side views painted by /api/paint


SERVER_ONLY = {"use_paint", "rounds", "prompt", "negative", "seed", "steps"}


def block_params(req) -> BlockParams:
    return BlockParams(**req.model_dump(exclude=SERVER_ONLY))


@app.post("/api/blocks")
def api_blocks(req: BlockReq):
    if not state["front"]:
        raise HTTPException(400, "Make or upload a front image first.")
    views = block_views()
    t = time.time()
    try:
        vol, stats = build_blocks(get_body() if req.use_body else None, views, block_params(req))
    except ValueError as err:
        raise HTTPException(400, str(err))
    if req.use_paint:
        import paint
        stats["painted_views"] = paint.apply_saved(vol, vol.frame, OUTPUT)
    state["volume"] = vol
    save_blocks(vol)
    stats["seconds"] = round(time.time() - t, 2)
    state["block_stats"] = stats
    return stats


class ReviewReq(BlockReq):
    rounds: int = 2


@app.post("/api/review")
def api_review(req: ReviewReq):
    """Build, then let the local vision model (Qwen4, see engines.py and review.py) check the shape against
    the images and pick among variants of the settings, for `rounds` rounds."""
    import review
    if not state["front"]:
        raise HTTPException(400, "Make or upload a front image first.")
    if not review.available():
        raise HTTPException(503, "로컬 AI(Qwen4)가 켜져 있지 않아요. 왼쪽 '로컬 AI'에서 시작해 주세요.")
    views = block_views()
    params = block_params(req)
    t = time.time()
    try:
        vol, stats, best, history = review.review_and_fix(get_body() if req.use_body else None, views, params,
                                                          rounds=max(1, min(5, req.rounds)))
    except ValueError as err:
        raise HTTPException(400, str(err))
    state["volume"] = vol
    save_blocks(vol)
    stats["seconds"] = round(time.time() - t, 2)
    stats["review"] = history
    stats["params"] = asdict(best)
    state["block_stats"] = stats
    return stats


class PaintReq(BlockReq):
    prompt: str = GenReq.model_fields["prompt"].default
    negative: str = ""
    seed: int = 1234
    steps: int = 28


@app.post("/api/paint")
def api_paint(req: PaintReq):
    """Build, then let SDXL draw the sides no input image shows squarely, on the model itself
    (see paint.py). Generates six inpainted views; takes a few minutes."""
    import paint
    if not state["front"]:
        raise HTTPException(400, "Make or upload a front image first.")
    views = block_views()
    t = time.time()
    try:
        vol, stats = build_blocks(get_body() if req.use_body else None, views, block_params(req))
    except ValueError as err:
        raise HTTPException(400, str(err))
    paint.clear_saved(OUTPUT)
    with GPU:
        pipe = models.sd_inpaint()
        stats["painted_views"] = paint.paint(pipe, vol, vol.frame, req.prompt, req.negative, OUTPUT,
                                             seed=req.seed, steps=req.steps,
                                             log=lambda m: print(m, flush=True))
    state["volume"] = vol
    save_blocks(vol)
    stats["seconds"] = round(time.time() - t, 2)
    state["block_stats"] = stats
    return stats


def save_blocks(vol):
    # the smoothed-shape normals are what make the stacked cubes read as one surface
    block_mesh(vol).export(OUTPUT / "blocks.glb", include_normals=True)


@app.get("/api/blocks.glb")
def blocks_glb():
    return glb_response("blocks.glb")


@app.post("/api/editor/export")
def editor_export():
    if state["volume"] is None:
        raise HTTPException(400, "Build the block model first.")
    return to_editor(state["volume"])


class EditorImport(BaseModel):
    voxels: list
    height_m: float = 1.6


@app.post("/api/editor/import")
def editor_import(req: EditorImport):
    try:
        vol = from_editor({"voxels": req.voxels}, req.height_m)
    except (ValueError, IndexError) as err:
        raise HTTPException(400, f"Bad voxel data: {err}")
    state["volume"] = vol
    save_blocks(vol)
    stats = {"blocks": int(vol.occ.sum()), "grid": [int(vol.shape[1]), int(vol.shape[0]), int(vol.shape[2])],
             "block_m": round(vol.s, 4), "from_editor": True}
    state["block_stats"] = stats
    return stats


# ---------------------------------------------------------------- the local vision model
class LlmReq(BaseModel):
    engine: str | None = None
    pack: str | None = None
    with_engine: bool | None = None
    folder: str = ""


def llm(f, *a):
    try:
        return f(*a)
    except (ValueError, RuntimeError, OSError) as err:
        raise HTTPException(400, str(err))


@app.get("/api/llm")
def llm_status():
    return llm(engines.status)


@app.post("/api/llm/plan")
def llm_plan(req: LlmReq):
    """What an installation would download; changes nothing."""
    return llm(engines.plan, req.engine or engines.recommended_engine(), req.pack, req.with_engine)


@app.post("/api/llm/install")
def llm_install(req: LlmReq):
    """Runs in the background; progress in GET /api/llm."""
    if engines.job.running:
        raise HTTPException(409, "이미 설치하는 중이에요.")

    def work():
        try:
            engines.install(req.engine or engines.recommended_engine(), req.pack, req.with_engine)
        except Exception:
            pass                                        # kept in engines.job.error
    threading.Thread(target=work, daemon=True).start()
    return {"ok": True}


@app.post("/api/llm/cancel")
def llm_cancel():
    engines.job.stop.set()
    return {"ok": True}


@app.post("/api/llm/start")
def llm_start(req: LlmReq):
    if state["front"]:
        block_views()                                   # normal maps the review will need, while there is graphics memory for them
    models.release()
    return llm(engines.start, req.engine, req.pack)


@app.post("/api/llm/stop")
def llm_stop():
    return {"stopped": llm(engines.stop)}


@app.post("/api/llm/use")
def llm_use(req: LlmReq):
    """Also look for engines and models in this folder."""
    return llm(engines.use, req.folder)


@app.post("/api/llm/folder")
def llm_folder(req: LlmReq):
    llm(engines.put, req.folder)
    return {"folder": str(engines.home())}


@app.get("/api/status")
def status():
    return {
        "cuda": bool((engines.computer()["gpu"] or {}).get("nvidia")),
        **{v: bool(state[v]) for v in VIEWS},
        "editor": EDITOR,
        "model": state["model_stats"],
        "blocks": state.get("block_stats") if state["volume"] is not None else None,
    }


if EDITOR:                                                              # only inside a full Sculta checkout
    for part in ("voxel-studio", "lib", "wasm"): app.mount(f"/sculta/{part}", StaticFiles(directory=SCULTA / part, html=True), name=part)
app.mount("/", StaticFiles(directory=HERE / "web", html=True), name="web")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("STUDIO_PORT", 8770)))
