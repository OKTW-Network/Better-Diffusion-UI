# Third-Party Notices

Better Diffusion UI is licensed under the Apache License 2.0 (see `LICENSE`).
It includes code adapted from the projects below, which remain under their own licenses.

## Source code

| Component | Used in | License | Copyright |
|---|---|---|---|
| [QinpengCui/ER-SDE-Solver](https://github.com/QinpengCui/ER-SDE-Solver) | `backend/better_diffusion_ui/pipelines/schedulers.py` (ER-SDE step) | MIT | Copyright (c) 2023 Qinpeng Cui |
| [crowsonkb/k-diffusion](https://github.com/crowsonkb/k-diffusion) | `backend/better_diffusion_ui/pipelines/schedulers.py` (DPM++ 3M SDE third-order weight) | MIT | Copyright (c) 2022 Katherine Crowson |
| [madebyollin/taesd](https://github.com/madebyollin/taesd) | `backend/better_diffusion_ui/preview.py` (TAESD decoder layout) | MIT | Copyright (c) 2023 Ollin Boer Bohan |
| [madebyollin/taehv](https://github.com/madebyollin/taehv) | `backend/better_diffusion_ui/preview.py` (TAEHV decoder layout) | MIT | Copyright (c) 2025 Ollin Boer Bohan |
| [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) | `backend/better_diffusion_ui/pipelines/quant.py` (Hadamard weight rotation, modified) | Apache-2.0 | Copyright (c) 2025 Comfy Org |
| [huggingface/diffusers](https://github.com/huggingface/diffusers) | `backend/better_diffusion_ui/pipelines/anima.py` (rotary embedding, attention and AdaLN, modified), `backend/better_diffusion_ui/pipelines/krea2.py` (attention and transformer block, modified), `backend/better_diffusion_ui/pipelines/z_image.py` (rotary embedding and attention, modified), `backend/better_diffusion_ui/pipelines/gguf_blocks.py` (GGUF block decoding, modified) | Apache-2.0 | Copyright 2026 The HuggingFace Team |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | `backend/better_diffusion_ui/pipelines/gguf_blocks.py` (GGUF block decoding, modified), `backend/better_diffusion_ui/pipelines/loading.py` (inverse of the Qwen3.5 conversion) | MIT | Copyright (c) 2023 Georgi Gerganov |
| [GumGum10/comfyui-anima-3-8B](https://github.com/GumGum10/comfyui-anima-3-8B) | `backend/better_diffusion_ui/pipelines/anima_3_8b.py` (Semantic Connector v2, modified) | MIT | Copyright (c) 2026 GumGum10 contributors |
| [hanjq17/Spectrum](https://github.com/hanjq17/Spectrum) | `backend/better_diffusion_ui/pipelines/cache.py` (Chebyshev ridge forecast, modified) | MIT | Copyright (c) 2026 Jiaqi Han |
| [H-EmbodVis/EasyCache](https://github.com/H-EmbodVis/EasyCache) | `backend/better_diffusion_ui/pipelines/cache.py` (output change estimate, modified) | Apache-2.0 | EasyCache authors (no copyright line given upstream) |
| [horseee/DeepCache](https://github.com/horseee/DeepCache) | `backend/better_diffusion_ui/pipelines/sdxl.py` (shallow U-Net pass, modified) | Apache-2.0 | Copyright 2023 Xinyin Ma |
| [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | `backend/better_diffusion_ui/vendor/pipeline_moss_image.py` (MOSS-Image modeling and pipeline, modified) | Apache-2.0 | OpenMOSS Team (no copyright line given upstream) |

## Portable releases

| Component | Location | License | Copyright |
|---|---|---|---|
| [uv](https://github.com/astral-sh/uv) | `app/bin/uv.exe` (Windows) / `app/bin/uv` (Linux) | MIT OR Apache-2.0 (used under MIT) | Copyright (c) 2025 Astral Software Inc. |
| [Geist](https://github.com/vercel/geist-font) font | `app/frontend/dist/assets/` | SIL Open Font License 1.1 (full text in `app/Geist-OFL.txt`) | Copyright 2024 The Geist Project Authors |
| npm packages bundled into the web UI (React, Base UI, TanStack Query, lucide-react, ...) | `app/frontend/dist/assets/` | MIT, ISC, Apache-2.0 (full list and texts in `app/frontend/dist/.vite/license.md`, generated at build time) | Their respective authors |

Model weights downloaded at runtime are not part of this project and are governed by their own licenses.

## comfy-kitchen NOTICE

```
ComfyKitchen
Copyright (c) 2025 Comfy Org. All rights reserved.
```

The Apache License 2.0 text is in `LICENSE`.

## MIT License

Applies to ER-SDE-Solver, k-diffusion, taesd, taehv, comfyui-anima-3-8B, llama.cpp, Spectrum and uv, each under the copyright line listed above.

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
