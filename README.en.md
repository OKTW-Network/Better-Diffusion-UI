<img width="960" height="200" alt="AI Slop" src="https://github.com/user-attachments/assets/3df91fd6-429a-471a-ad0d-cad65281040c" />

# Better Diffusion UI [![CI](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml/badge.svg)](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml) [![GitHub Release](https://img.shields.io/github/v/release/OKTW-Network/Better-Diffusion-UI)](https://github.com/OKTW-Network/Better-Diffusion-UI/releases) [![GitHub Downloads (all assets, all releases)](https://img.shields.io/github/downloads/OKTW-Network/Better-Diffusion-UI/total)](https://github.com/OKTW-Network/Better-Diffusion-UI/releases/latest)

[繁體中文](README.md) | English

A web UI for running AI image generation models locally, designed to work comfortably on both desktop and mobile.

| Desktop | Mobile |
| :---: | :---: |
| <img src="https://github.com/user-attachments/assets/122e1ecc-6f6b-4c63-a03e-9778f953f003" alt="Better Diffusion UI desktop screenshot" width="604" /> | <img src="https://github.com/user-attachments/assets/14aa1cb1-9e27-450b-b7b6-335f7b5d1b18" alt="Better Diffusion UI mobile screenshot" width="157" /> |

## Features

- **Self-contained & portable**: First launch automatically sets up Python and PyTorch inside one folder without cluttering your system. Pick a model and click **Generate** to auto-download and start generating.
- **NVIDIA, AMD, and Intel GPUs**: Works across Windows, Linux, and WSL2, automatically detecting your hardware and installing the matching PyTorch build.
- **Multiple architectures, Model Manager & Civitai**: Supports SDXL, Anima, Anima 3.8B, MOSS-Image, Krea 2, and Z-Image, along with LoRAs, quantized `.safetensors`, and `.gguf` weights. Built-in **Models** manager with Civitai search, one-click download, and automatic cover and trigger-word lookup.
- **Fast and memory-friendly**: Offers multi-level CPU Offload and live sidebar VRAM/RAM estimates so lower-VRAM GPUs can still run large models, paired with parallel fast loading, `torch.compile`, low-precision acceleration, INT8 Attention, and step-skipping Cache (with per-model calibration).
- **Streamlined workflow**: Supports batch generation, Profiles (save, switch, and partially apply settings), Danbooru tag autocomplete, and A1111 prompt weighting (SDXL / Anima). Generated PNGs embed full parameters for one-click restore from history.
- **Desktop and mobile friendly**: Scan a QR code to control and watch live previews from a phone or tablet on your LAN. The UI supports English, Traditional Chinese, Simplified Chinese, and Japanese.

---

## Quick Start

### Supported GPUs

Supports Windows x64, Linux x86_64 (including WSL2), and Linux arm64 (NVIDIA only):

- **NVIDIA**: GTX 16 / RTX 20 series and newer, driver ≥ 580 (595+ recommended).
- **AMD**: RX 7000 / 9000 series and RDNA 3 / 3.5 APUs (see [AMD's compatibility list](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)).
- **Intel**: Arc A / B series discrete GPUs and Core Ultra integrated graphics, latest driver recommended (see [Intel's prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html)).

### Download & Launch

1. Download the portable package for your platform from [Releases](https://github.com/OKTW-Network/Better-Diffusion-UI/releases/latest) (or from [CI Artifacts](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml?query=branch%3Amain+is%3Asuccess) for the latest dev build; GitHub login required) and extract it to a folder with plenty of free space.
2. Start the server:
   - **Windows**: Double-click `start.bat` (local access only, default `http://127.0.0.1:8765`). To access from a phone or tablet on your LAN, run `start-lan.bat` and scan the QR code printed in the terminal.
   - **Linux / WSL2**: First install a C compiler (used for `torch.compile`) and complete the prerequisites under **Linux / WSL2 Notes** below, then extract and run the launcher:

     ```sh
     sudo apt install build-essential   # Debian / Ubuntu
     tar -xzf better-diffusion-ui-<version>-linux-x64.tar.gz   # use -linux-arm64.tar.gz for arm64
     cd "Better Diffusion UI"
     ./start.sh                         # use ./start-lan.sh for LAN access
     ```

3. On first run, the runtime and PyTorch will download automatically (this may take a few minutes). Once ready, open the URL printed in the terminal in your browser.

> [!TIP]
> The URL includes your login token, and your browser remembers it after the first visit. If the **Sign in** screen appears, paste the contents of `data/token`. To use a different port, launch from a terminal with `--port 9000`.

---

## Models & Data

### Models, LoRAs & Formats

- **Default models & Civitai**: Default models in the dropdown auto-download. The **Models** page in the sidebar lets you browse local models, set covers and trigger words, and auto-fill them from Civitai. Switch to **Civitai** to search (or paste a model URL) and download in one click; some models require adding a Civitai API key.
- **Krea 2**: The main diffusion model requires accepting the Krea 2 license terms, so it is not auto-downloaded. Download weights from Hugging Face ([`krea/Krea-2-Raw`](https://huggingface.co/krea/Krea-2-Raw), [`krea/Krea-2-Turbo`](https://huggingface.co/krea/Krea-2-Turbo), or [`Comfy-Org/Krea-2`](https://huggingface.co/Comfy-Org/Krea-2)) into `data/models/krea2/transformer/`, or search and download under **Models → Civitai** (still subject to the model's license). The text encoder and VAE auto-download on first generation; select Raw or Turbo to match your weights (Turbo defaults to 8 steps, CFG 1, and no negative prompt).
- **Z-Image**: All components auto-download. The official Turbo weights are fp32, so its diffusion model is about 24.6 GB (12.3 GB for the base model) and needs about 25 GB of free RAM while loading. To save space or RAM, add a bf16 or quantized version yourself. Turbo defaults to 8 steps, CFG 1, and no negative prompt.
- **LoRAs**: Supports common kohya, ComfyUI, and diffusers formats—place them in the architecture's `lora/` folder to adjust strength from the generation screen. Once you settle on strengths for batch generation, enable **Fuse LoRA** in the **System** tab to eliminate per-step overhead.
- **Quantized models & GGUF**: Supports common ComfyUI and Unsloth quantized `.safetensors` (FP8 / INT8 / W4A8, etc.) as well as `.gguf` (Q2_K–Q8_0, IQ4) for diffusion models and text encoders (for SDXL, only the UNet supports GGUF; use the Split architecture). Place them in the matching component folder for automatic detection. Enable **Faster Quantized Models** in the **System** tab (W4A4, FP8, and Intel GPUs also require `torch.compile`; `torch.compile` is also recommended for GGUF for speed close to unquantized weights).

### Folder Locations

All personal data lives under `data/` (override with `BETTER_DIFFUSION_UI_DATA`): `data/outputs/` stores generated PNGs (organized by date, with embedded parameters) and `data/profiles/` stores Profiles (`.json`). Place custom models and LoRAs in the matching folder below:

| Architecture | Model Folder | Component Subfolders |
| :--- | :--- | :--- |
| **SDXL** | `data/models/sdxl/` | `checkpoint/`, `vae/`, `lora/` (split models replace `checkpoint/` with `unet/`, `text_encoder/`, `text_encoder_2/`) |
| **Anima** | `data/models/anima/` | `transformer/`, `text_encoder/`, `vae/`, `lora/` |
| **Anima 3.8B** | `data/models/anima_3_8b/` | `transformer/`, `text_encoder_2/`, `lora/` (shares `text_encoder/` and `vae/` from `anima/`) |
| **MOSS-Image** | `data/models/moss_image/` | `transformer/`, `text_encoder/`, `vae/`, `lora/` |
| **Krea 2 (Raw / Turbo)** | `data/models/krea2/` | `transformer/`, `text_encoder/`, `vae/`, `lora/` |
| **Z-Image** | `data/models/z_image/` | `transformer/`, `text_encoder/`, `vae/`, `lora/` |
| **Z-Image Turbo** | `data/models/z_image_turbo/` | `transformer/` (shares `text_encoder/`, `vae/`, and `lora/` from `z_image/`) |

Sharded `.safetensors` weights, symlinks, and Windows shortcuts (`.lnk`, local paths only; network paths are not supported) are supported. Click refresh in the UI after adding files.

---

## Memory & CPU Offload

Estimates are for generating `1024×1024` images; actual usage varies with resolution, system overhead, and weight precision (keep **VAE Tiling** enabled for high resolutions). The settings sidebar also displays a live estimated peak VRAM bar under the GPU name based on the current model, resolution, and settings—hover or click it to view the per-stage breakdown and RAM used by offload.

| Architecture | `Off` (Full GPU) | `Model` (Default) | `Streaming` | Recommended RAM |
| :--- | :--- | :--- | :--- | :--- |
| **SDXL** / **Anima** | 8–12 GB | 6–8 GB | 4–6 GB | 16 GB+ |
| **Anima 3.8B** | 20–24 GB | 12 GB | 6–8 GB | 32 GB+ |
| **MOSS-Image** (Quantized / Full) | 20–24 / 32 GB | 12–16 / 20–24 GB | 6–8 GB | 32+ / 48–64 GB |
| **Krea 2** (Quantized / Full) | 24+ / 40–48 GB | 16–20 / 32 GB | 6–8 GB | 32+ / 64 GB+ |
| **Z-Image** | 24 GB | 16 GB | 4–6 GB | 32 GB+ |

Choose a **CPU Offload** mode in the **System** tab to match your hardware:

- **`Off` (Full GPU)**: Fastest when VRAM is sufficient; keeps the entire model in VRAM.
- **`Model` (Default)**: Loads one component onto the GPU at a time—nearly as fast as `Off` with much lower VRAM. For APUs and integrated GPUs (which share system RAM with the CPU), prefer `Off` or `Model` whenever memory allows to avoid unnecessary copies.
- **`Streaming`**: Asynchronously prefetches layers so 6–8 GB VRAM GPUs can run medium and large models; 32 GB+ RAM recommended.
- **`Sequential`**: Lowest VRAM usage and avoids pinning the full model in RAM; best for 4–6 GB VRAM or running large models on 16 GB RAM, at the cost of being the slowest mode.

> [!TIP]
> If insufficient RAM causes model loading to fail or slow down severely, turn off **Fast Model Loading** in the **System** tab to fall back to memory-mapped loading so the OS can reclaim weight pages under memory pressure.

---

## Update & Uninstall

The program directory has three folders: `app/` (the app itself), `data/` (models, outputs, and settings), and `runtime/` (Python and package cache managed by `uv`; safe to delete and rebuilt on next launch).

- **Update**: Keep `data/` and `runtime/`, **delete the entire `app/` folder first** (do not overwrite it in place), then copy in the new `app/` folder and any updated launcher scripts in the root directory. The next launch reuses `runtime/` cache and rebuilds the environment automatically.
- **Uninstall**: Simply delete the entire program folder. Caches outside the folder may remain for Triton / `torch.compile` (see Troubleshooting below) and AMD's `~/.miopen`.

---

## FAQ & Troubleshooting

<details>
<summary><strong>Windows warns that long path support is disabled on startup</strong></summary>

PyTorch package paths can exceed Windows' default 260-character limit. Open an administrator Command Prompt, run the command below, and reboot:

```bat
reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f
```

</details>

<details>
<summary><strong>Multiple GPUs, or the wrong GPU was detected</strong></summary>

Auto-detection priority is **NVIDIA > AMD > Intel** (each environment supports one GPU vendor at a time).

- **Switch between GPUs from the same vendor**: Pick the card in the **GPU** dropdown under the **System** tab (**Auto** selects the discrete GPU with the most VRAM).
- **Switch vendor / reinstall the environment**: Run the matching command from Command Prompt (use `./setup.sh` on Linux / WSL2):

  ```bat
  setup.bat --gpu nvidia
  setup.bat --gpu amd
  setup.bat --gpu intel
  ```

  If AMD architecture detection fails or you have multiple AMD GPUs, specify the architecture before reinstalling:

  ```bat
  set ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201
  setup.bat --gpu amd
  ```

- **Hide specific GPUs before launch**: Set the environment variable before running `start.bat` (on Linux / WSL2, prefix the command without `set`, e.g., `CUDA_VISIBLE_DEVICES=1 ./start.sh`):
  - NVIDIA: `set CUDA_VISIBLE_DEVICES=1` (add `set CUDA_DEVICE_ORDER=PCI_BUS_ID` to match `nvidia-smi` ordering)
  - AMD: `set HIP_VISIBLE_DEVICES=1`
  - Intel: `set ONEAPI_DEVICE_SELECTOR=level_zero:1`

</details>

<details>
<summary><strong>torch.compile fails, or Triton / compiler errors appear</strong></summary>

`torch.compile` uses Triton, which requires the corresponding system components:

- **NVIDIA (Windows)**: Install the latest [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). Visual Studio Build Tools is not required.
- **AMD (Windows)**: In addition to the latest Visual C++ Redistributable, [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) with **Desktop development with C++** is recommended. Without it, a warning is shown and the bundled TinyCC is used, though compilation may fail.
- **Intel (Windows)**: Requires [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) with **Desktop development with C++**. Once installed, run `start.bat` normally (it loads the compiler environment automatically). If running from source, launch from **x64 Native Tools Command Prompt for VS** instead.
- **Linux / WSL2**: Install `gcc` or `clang` (on Debian / Ubuntu: `sudo apt install build-essential`).
- **NVIDIA GTX 16 / RTX 20 series (all platforms)**: Outside Triton's official support starting with Triton 3.3, so `torch.compile` and related optimizations may fail or provide no speedup.

If compilation fails after a driver or app update, delete these cache folders and try again:

- Windows: `%USERPROFILE%\.triton\cache\`, `%TEMP%\torchinductor_<username>\`
- Linux / WSL2: `~/.triton/cache/`, `/tmp/torchinductor_<username>/`

If Triton still cannot run on your setup, run `setup.bat --no-triton` (`./setup.sh --no-triton` on Linux / WSL2) to disable Triton. All models remain usable; only `torch.compile` and **Faster Quantized Models** modes that depend on it (W4A4, FP8, and Intel GPUs) are disabled.

</details>

<details>
<summary><strong>Linux / WSL2 Notes</strong></summary>

#### GPU Prerequisites (Linux / WSL2)

- **NVIDIA**: No CUDA Toolkit is needed, but `nvidia-smi` must be available for auto-detection:
  - Native Linux: Install the NVIDIA driver (≥ 580, 595+ recommended) with `nvidia-smi`.
  - WSL2: Install only the Windows driver (which automatically provides `/usr/lib/wsl/lib/nvidia-smi`). Do **not** install a Linux display driver or a `cuda` package containing a driver inside WSL2.

- **Intel**:
  - Native Linux: Follow [Intel's prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html) to install the Linux driver and compute packages.
  - WSL2: After installing the latest Intel graphics driver on Windows, run inside WSL2 (see [Intel's prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html)):

    1. Install the Intel GPU compute packages:

       ```sh
       sudo apt install -y libze1 libze-intel-gpu1 intel-opencl-icd clinfo libze-dev intel-ocloc
       ```

    2. Remove the legacy packages pulled in by the step above:

       ```sh
       sudo apt remove --purge -y intel-opencl-icd-legacy libze-intel-gpu-legacy1-1 intel-ocloc-legacy
       ```

    3. Specify Intel manually when setting up, since WSL2 cannot auto-detect Intel GPUs:

       ```sh
       ./setup.sh --gpu intel
       ```

- **AMD**: On native Linux, install a supported driver. On WSL2, install a supported Windows driver; the architecture is detected automatically through it (if detection fails, see **Multiple GPUs, or the wrong GPU was detected** above to override the architecture).

#### Other WSL2 Notes

- **Use the Linux filesystem**: Extract under a Linux path like `~/`, not `/mnt/c`, or model loading will be very slow.
- **LAN access from mobile**: Enable mirrored networking (`networkingMode=mirrored` in `.wslconfig`) or configure port forwarding on Windows before running `./start-lan.sh`.
- **Sharing data with the Windows build**: Before first launch, run `ln -s "/mnt/c/Better Diffusion UI/data" data` to share models and images, but do not run both instances at the same time.

</details>

<details>
<summary><strong>Running from Source</strong></summary>

Requires [uv](https://docs.astral.sh/uv/), Node.js, and [pnpm](https://pnpm.io/):

```sh
cd frontend && pnpm install && pnpm build
cd ../backend && uv run --no-project install_torch.py
uv run better-diffusion-ui
```

</details>

> When reporting an issue, please attach `data/logs/latest.log`.

---

## License

This project is licensed under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party components and bundled software licenses.

Model weights are not part of this project; follow each model's original license when downloading and using them.
