# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Surface normals from one image: Lotus-D normal (Apache-2.0, github.com/EnVision-Research/Lotus).

A minimal re-implementation of the official single-step inference (infer.py, LotusDPipeline):
RGB in [-1, 1] -> VAE latent -> one UNet pass at t=999 with the "prediction" task embedding and
an empty prompt -> VAE decode -> [0, 1] -> normal = 2x - 1.
The output is in the camera frame of the image; `to_camera` converts it to this project's
convention (x = image right, y = image up, z = toward the viewer).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent / "models" / "lotus-normal-d-v1-1"


class LotusNormal:
    def __init__(self, path: Path = MODEL_DIR, device: str = "cuda", dtype=None):
        dtype = dtype or (torch.float16 if device != "cpu" else torch.float32)
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
        self.device, self.dtype = device, dtype
        self.vae = AutoencoderKL.from_pretrained(path, subfolder="vae", torch_dtype=dtype).to(device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(path, subfolder="unet", torch_dtype=dtype).to(device).eval()
        tok = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(path, subfolder="text_encoder", torch_dtype=dtype).to(device).eval()
        with torch.no_grad():
            ids = tok("", padding="do_not_pad", max_length=tok.model_max_length, truncation=True,
                      return_tensors="pt").input_ids.to(device)
            self.prompt = te(ids)[0]
        del te                                                      # only the empty-prompt embedding is needed
        e = torch.tensor([[1.0, 0.0]], device=device)
        self.task = torch.cat([torch.sin(e), torch.cos(e)], -1).to(dtype)
        self.sf = self.vae.config.scaling_factor

    def to(self, device: str):
        self.vae.to(device); self.unet.to(device)
        self.prompt, self.task = self.prompt.to(device), self.task.to(device)
        self.device = device
        return self

    @torch.no_grad()
    def __call__(self, rgb: Image.Image, max_res: int = 1024) -> np.ndarray:
        """(H, W, 3) unit normals in the model's raw output frame (see to_camera)."""
        x = torch.from_numpy(np.asarray(rgb.convert("RGB"), np.float32)).permute(2, 0, 1)[None] / 127.5 - 1
        H, W = x.shape[-2:]
        k = max_res / max(H, W)
        h, w = int(round(H * k / 8) * 8), int(round(W * k / 8) * 8)
        x = F.interpolate(x, (h, w), mode="bilinear", align_corners=False).to(self.device, self.dtype)
        lat = self.vae.encode(x).latent_dist.mode() * self.sf
        t = torch.tensor(999, device=self.device)
        pred = self.unet(lat, t, encoder_hidden_states=self.prompt, class_labels=self.task, return_dict=False)[0]
        img = self.vae.decode(pred / self.sf, return_dict=False)[0].float()
        img = F.interpolate(img, (H, W), mode="bilinear", align_corners=False)[0]
        n = img.clamp(-1, 1).permute(1, 2, 0).cpu().numpy()          # decode range [-1, 1] = 2 * [0, 1] - 1
        return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6)


# Axis signs that turn the raw output into (x right, y up, z toward the viewer). Measured on a
# generated front view against the reference body's own normals: raw x correlates -0.74 with
# image-right, raw y +0.62 with up, raw z +0.44 with toward-the-viewer.
RAW_TO_CAMERA = np.array([-1.0, 1.0, 1.0])


def to_camera(n: np.ndarray) -> np.ndarray:
    return n * RAW_TO_CAMERA
