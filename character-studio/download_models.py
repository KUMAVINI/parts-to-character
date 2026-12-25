# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Download the models Character Studio uses into ./models (never committed to git).

    python download_models.py          what picture -> 3D model needs (about 6 GB)
    python download_models.py --all    also the picture generator (about 9 GB more)"""
import os
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent / "models"

MODELS = {
    # Anime SDXL image model (CreativeML Open RAIL++-M) - diffusers folders only
    "animagine-xl-4.0": ("cagliostrolab/animagine-xl-4.0", [
        "model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*",
        "tokenizer/*", "tokenizer_2/*", "unet/*", "vae/config.json"]),
    # fp16-safe SDXL VAE (MIT)
    "sdxl-vae-fp16-fix": ("madebyollin/sdxl-vae-fp16-fix", ["config.json", "diffusion_pytorch_model.safetensors"]),
    # Depth control: images follow the reference body's rendered depth (Apache-2.0)
    "controlnet-depth-sdxl": ("xinsir/controlnet-depth-sdxl-1.0", ["config.json", "diffusion_pytorch_model.safetensors"]),
    # Monocular depth (CC-BY-NC-4.0: non-commercial; swap in the Small model, Apache-2.0, for commercial use)
    "depth-anything-v2-large": ("depth-anything/Depth-Anything-V2-Large-hf", ["*.json", "model.safetensors"]),
    # Surface normals for the ECON-style surface integration: Lotus-D (Apache-2.0; fine-tuned from
    # Stable Diffusion 2, whose OpenRAIL++-M use restrictions may also apply). Inference is in normals.py.
    "lotus-normal-d-v1-1": ("jingheya/lotus-normal-d-v1-1", [
        "model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "unet/*", "vae/*"]),
}

GENERATE = ("animagine-xl-4.0", "sdxl-vae-fp16-fix", "controlnet-depth-sdxl")       # only for drawing new pictures

# Reference body: VRoid Studio sample "Sendagaya Shino" (license in the VRM meta: CC0), via a GitHub mirror.
BODY_URL = "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Sendagaya_Shino.vrm"


def main():
    ROOT.mkdir(exist_ok=True)
    for name, (repo, patterns) in MODELS.items():
        if name in GENERATE and "--all" not in sys.argv:
            continue
        print(f"== {name} <- {repo}", flush=True)
        snapshot_download(repo, local_dir=ROOT / name, allow_patterns=patterns)
    body = ROOT / "mannequin" / "Sendagaya_Shino.vrm"
    if not body.exists():
        print(f"== reference body <- {BODY_URL}", flush=True)
        body.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(BODY_URL, body)
    # rembg's anime background-removal model (isnet-anime) and its general one (isnet-general-use, Apache-2.0) land in models/u2net on first use.
    os.environ["U2NET_HOME"] = str(ROOT / "u2net")
    from rembg import new_session
    for name in ("isnet-anime", "isnet-general-use"):
        new_session(name, providers=["CPUExecutionProvider"])
    print("ALL_MODELS_READY", flush=True)


if __name__ == "__main__":
    main()
