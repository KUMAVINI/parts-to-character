# Licences and origins

[한국어 요약](#한국어-요약)

## This project

Copyright (C) 2026 KUMAVINI. This program is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option)
any later version. It comes WITHOUT ANY WARRANTY. Full text: [LICENSE](LICENSE).

## Included in this repository

| What | Where | Origin and licence |
|---|---|---|
| Sculta core | `crates/sculta-core` | [Sculta](https://github.com/wrong-nebula/sculta) 0.4.8-dev, copyright its authors, GPL-3.0-or-later. `src/` and `Cargo.toml` are unchanged; tests and examples were left out. |
| Build settings | `Cargo.toml`, `Cargo.lock`, `clippy.toml` | from Sculta, GPL-3.0-or-later; `Cargo.toml` and `Cargo.lock` cut down in December 2026 to the two crates used here |
| `sculta-image` | `crates/sculta-image` | written for this project on top of Sculta core, GPL-3.0-or-later. It is not part of Sculta. |
| Drawings | `character-studio/characters/*/*.png`, also shown in `character-studio/docs/*.jpg` | generated for this project with Animagine XL 4.0 (CreativeML Open RAIL++-M). They are not meant to show any existing character. |
| Renders | `character-studio/docs/*.jpg` | made with this project; face, eyes and hands come from the CC0 sample below |

This is not an official Sculta project and is not endorsed by its authors.

## Downloaded by the installer, not included

| What | Used for | Licence |
|---|---|---|
| [VRoid Studio sample "Sendagaya Shino"](https://github.com/madjin/vrm-samples) | body, face, eyes, hands | CC0 (stated in the file) |
| [Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf) | automatic way | **CC-BY-NC-4.0: non-commercial use only** |
| [Lotus normal v1.1](https://huggingface.co/jingheya/lotus-normal-d-v1-1) | automatic way | Apache-2.0; made from Stable Diffusion 2, whose OpenRAIL++-M terms may also apply |
| [rembg](https://github.com/danielgatis/rembg) with `isnet-anime`, `isnet-general-use` | cutting out the subject | MIT; the networks have their own terms, see the rembg page |
| [Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0) (`--all`) | drawing new pictures | CreativeML Open RAIL++-M |
| [SDXL ControlNet depth](https://huggingface.co/xinsir/controlnet-depth-sdxl-1.0) (`--all`) | drawing new pictures | Apache-2.0 |
| [SDXL VAE fp16 fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) (`--all`) | drawing new pictures | MIT |
| Python and Rust packages (`requirements.txt`, `Cargo.lock`) | | each under its own licence |

## Optional, chosen by the user, run as separate programs

| What | Licence |
|---|---|
| [Basalt](https://github.com/jesdga95/basalt), [Strata](https://github.com/Niko1221/Strata), [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |
| Qwen4 packs | Apache-2.0 (check the page of the pack you choose) |
| NVIDIA run-time libraries, fetched with Basalt or llama.cpp | NVIDIA CUDA EULA |
| [three.js](https://github.com/mrdoob/three.js), loaded from a CDN for previews and the page | MIT |

## Commercial use

The code may be used commercially under the GPL. The **automatic way** uses Depth Anything V2 Large, which is non-commercial.
**Characters from parts** and the **MCP tools** do not use it. You also need the rights to the drawings you put in.
This is a summary, not legal advice; the original licences decide.

## 한국어 요약

- **이 프로젝트의 코드:** GPL-3.0 또는 그 이후 버전. 고쳐서 배포하면 소스도 같은 라이선스로 공개해야 합니다. 보증은 없습니다.
- **Sculta:** `crates/sculta-core`는 [Sculta](https://github.com/wrong-nebula/sculta)의 코드를 고치지 않고 가져온 것입니다(GPL-3.0-or-later,
  저작권은 원작자). 이 프로젝트는 Sculta의 공식 프로젝트가 아닙니다.
- **그림:** `characters/`의 그림은 Animagine XL 4.0으로 만들었고, 기존 캐릭터를 의도하지 않았습니다.
- **모델과 가중치:** 저장소에 들어 있지 않고 설치할 때 받습니다. 각각의 라이선스를 따릅니다.
- **상업적 사용:** 자동 방식은 비상업용 모델(Depth Anything V2 Large)을 써서 **상업적으로 쓸 수 없습니다.** 부품 조립과 MCP 도구는
  이 모델을 쓰지 않습니다. 넣는 그림의 권리는 직접 확인해야 합니다.
