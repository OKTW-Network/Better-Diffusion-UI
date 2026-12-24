<img width="960" height="200" alt="AI Slop" src="https://github.com/user-attachments/assets/3df91fd6-429a-471a-ad0d-cad65281040c" />

# Better Diffusion UI [![CI](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml/badge.svg)](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml) [![GitHub Release](https://img.shields.io/github/v/release/OKTW-Network/Better-Diffusion-UI)](https://github.com/OKTW-Network/Better-Diffusion-UI/releases) [![GitHub Downloads (all assets, all releases)](https://img.shields.io/github/downloads/OKTW-Network/Better-Diffusion-UI/total)](https://github.com/OKTW-Network/Better-Diffusion-UI/releases/latest)

[繁體中文](README.md) | English

A web UI for running AI image generation models locally, designed to work comfortably on both desktop and mobile.

| Desktop | Mobile |
| :---: | :---: |
| <img src="https://github.com/user-attachments/assets/122e1ecc-6f6b-4c63-a03e-9778f953f003" alt="Better Diffusion UI desktop screenshot" width="604" /> | <img src="https://github.com/user-attachments/assets/14aa1cb1-9e27-450b-b7b6-335f7b5d1b18" alt="Better Diffusion UI mobile screenshot" width="157" /> |

## Features

- **Self-contained environment**: First launch automatically sets up everything inside one folder without cluttering your system. Pick a model and click **Generate** to auto-download and start generating.
- **NVIDIA, AMD, and Intel GPU support**: Automatically detects your hardware and installs the matching PyTorch environment.
- **Fast and memory-friendly**: Supports parallel fast model loading, `torch.compile`, and low-precision acceleration, alongside CPU offload and quantized models so high-end GPUs run faster and lower-VRAM GPUs can still generate comfortably. An optional **Cache** reuses work between neighboring steps, trading small changes in the image for faster generation (best with ODE samplers such as Euler or DPM++ 2M).
- **Multiple architectures and LoRAs**: Supports SDXL, Anima, Anima 3.8B, MOSS-Image, and Krea 2, and lets you drop in your own models and LoRAs.
- **Desktop and mobile friendly**: Connect from a phone or tablet on your LAN by scanning a QR code, with live generation previews. The UI supports English, Traditional Chinese, Simplified Chinese, and Japanese, with Danbooru tag autocomplete (and A1111 prompt weighting syntax for SDXL and Anima). Generated PNGs embed full parameters for one-click restore from history.

---

## Quick Start

### Supported GPUs

| Vendor | Supported GPUs (Windows x64 / Linux x86_64; Linux arm64 is NVIDIA only) | Requirements & References |
| :--- | :--- | :--- |
| **NVIDIA** | GTX 16 / RTX 20 series and newer | Driver ≥ 580 (595+ recommended) |
| **AMD** | RX 7000 / 9000 series and RDNA 3 / 3.5 APUs | See [AMD's compatibility list](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html) |
| **Intel** | Arc A / B series discrete GPUs and Core Ultra integrated graphics | Latest driver recommended; see [Intel's prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html) |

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

### Update & Uninstall

The program directory has three folders: `app/` (the app itself), `data/` (models, outputs, and settings), and `runtime/` (Python and package cache managed by `uv`; safe to delete and rebuilt on next launch).

- **Update**: Keep `data/` and `runtime/`, **delete the entire `app/` folder first** (do not overwrite it in place), then copy in the new `app/` folder and any updated launcher scripts in the root directory. The next launch reuses `runtime/` cache and rebuilds the environment automatically.
- **Uninstall**: Simply delete the entire program folder. Caches outside the folder may remain for Triton / `torch.compile` (see Troubleshooting below) and AMD's `~/.miopen`.

---

## Hardware Requirements & CPU Offload Guide

### Estimated Memory Requirements

Estimates are for generating `1024×1024` images; actual usage varies with resolution, system overhead, and quantized weights (keep **VAE Tiling** enabled for high resolutions). The settings sidebar also displays an estimated peak VRAM bar under the GPU name based on the current model, resolution, and settings—hover or click it to view the per-stage breakdown and RAM used by CPU offload.

| Architecture | Model Size (approx.) | Recommended VRAM (`Off` / `Model` / `Streaming`) | Recommended System RAM |
| :--- | :--- | :--- | :--- |
| **SDXL** | ~6.5 GB | 10–12 GB / 6–8 GB / 4–6 GB | 16 GB+ |
| **Anima** | Original (2B): ~5.2 GB<br>2.9B: ~6.8 GB | Original: 8 GB / 6 GB / 4–6 GB<br>2.9B: 10–12 GB / 8 GB / 4–6 GB | 16 GB+ |
| **Anima 3.8B** | ~14–17 GB | 20–24 GB / 12 GB / 6–8 GB | 32 GB+ |
| **MOSS-Image** | Original: ~25 GB<br>Quantized: ~16 GB | Original: 32 GB / 20–24 GB / 6–8 GB<br>Quantized: 20–24 GB / 12–16 GB / 6–8 GB | Original: 48–64 GB<br>Quantized: 32 GB+ |
| **Krea 2 (Raw / Turbo)** | Original: ~32 GB<br>FP8 / INT8: ~17–20 GB | Original: 40–48 GB / 32 GB / 8 GB<br>Quantized: 24 GB+ / 16–20 GB / 6–8 GB | Original: 64 GB+<br>Quantized: 32 GB+ |

### Recommended CPU Offload Mode by Hardware

You can adjust **CPU Offload** in the **System** tab to trade speed for memory:

| Hardware Tier | Recommended Mode | Notes |
| :--- | :--- | :--- |
| **High-end**<br>(24–32 GB+ VRAM) | **`Off`** (Full GPU)<br>**`Model`** for very large unquantized models | Keeps the entire model in VRAM for maximum speed. For unquantized BF16 MOSS-Image or Krea 2, switching to `Model` if VRAM is tight has minimal speed impact. |
| **Upper mid-range**<br>(12–16 GB VRAM, 32 GB+ RAM) | **`Off`** for light models<br>**`Model`** for medium/large models<br>**`Streaming`** for very large models | SDXL and Anima fit fully in VRAM; Anima 3.8B and quantized MOSS-Image / Krea 2 work well with `Model` (one component on GPU at a time); use `Streaming` for unquantized large models. |
| **Mainstream**<br>(8 GB VRAM, 16–32 GB RAM) | **`Model`** for light models<br>**`Streaming`** for medium/large models | SDXL and Anima run nearly as fast with `Model` as full GPU; medium/large models use `Streaming` to asynchronously prefetch layers. `Streaming` recommends 32 GB+ RAM; with 16 GB, use quantized models or `Sequential`. |
| **Entry / Memory-constrained**<br>(4–6 GB VRAM, or 16 GB RAM with large models) | **`Streaming`** (enough RAM)<br>**`Sequential`** (low RAM) | `Sequential` uses the least VRAM and does not pin the whole model in RAM, making it suitable when both VRAM and RAM are tight, though it is the slowest mode. |
| **APU / Integrated GPU**<br>(AMD RDNA 3 / 3.5 APU, Intel Core Ultra) | Prefer **`Off`** or **`Model`** | Integrated GPUs share system RAM with the CPU. As long as available VRAM is sufficient, prefer `Off` or `Model` to avoid copying data back and forth within the same memory pool. |

> [!TIP]
> If insufficient RAM causes model loading to fail or slow down severely, turn off **Fast Model Loading** in the **System** tab to fall back to memory-mapped loading so the OS can reclaim weight pages under memory pressure.

---

## Where Are Images, Models, and LoRAs Stored?

All personal data lives under `data/` (override with the `BETTER_DIFFUSION_UI_DATA` environment variable):

- **Generated images**: Saved to `data/outputs/` (organized by date), with generation parameters embedded in PNG metadata.
- **Profiles**: Saved under `data/profiles/` (one `.json` file per profile). Use the **Profiles** panel in the sidebar to switch quickly, partially save or load fields, and edit profiles directly.
- **Custom models and LoRAs**: Default models in the dropdown auto-download. To use your own `.safetensors` models (including sharded weights), place them in the matching folder below and click refresh in the UI:

| Architecture | Model Folder | Component Subfolders |
| :--- | :--- | :--- |
| **SDXL** | `data/models/sdxl/` | `checkpoint/`, `vae/`, `lora/` (split models replace `checkpoint/` with `unet/`, `text_encoder/`, `text_encoder_2/`) |
| **Anima** | `data/models/anima/` | `transformer/`, `text_encoder/`, `vae/`, `lora/` |
| **Anima 3.8B** | `data/models/anima_3_8b/` | `transformer/`, `text_encoder_2/`, `lora/` (shares `text_encoder/` and `vae/` from `anima/`) |
| **MOSS-Image** | `data/models/moss_image/` | `transformer/`, `text_encoder/`, `vae/`, `lora/` |
| **Krea 2 (Raw / Turbo)** | `data/models/krea2/` | `transformer/`, `text_encoder/`, `vae/`, `lora/` |

- **Storing models elsewhere**: Symlinks and shortcuts (`.lnk`, Windows only; network paths are not supported) are supported inside the component subfolders.
- **Krea 2**: The main diffusion model requires accepting the Krea 2 license terms, so it is not auto-downloaded. Get it in either of two ways:
  - Download weights from Hugging Face ([`krea/Krea-2-Raw`](https://huggingface.co/krea/Krea-2-Raw), [`krea/Krea-2-Turbo`](https://huggingface.co/krea/Krea-2-Turbo), or [`Comfy-Org/Krea-2`](https://huggingface.co/Comfy-Org/Krea-2)) and place them in `data/models/krea2/transformer/`.
  - Search for Krea 2 under **Models → Civitai** and download it there (downloading indicates your acceptance of the model's license).

  The text encoder and VAE auto-download on first generation. Select the architecture matching your weights: Raw or Turbo (Turbo defaults to 8 steps, CFG 1, and no negative prompt).
- **Models & Civitai**: The **Models** page in the sidebar lets you browse local models, set covers and trigger words, and auto-fill them from Civitai. Click **Civitai** to search (or paste a model URL) and download in one click; some models require adding an API key created in your Civitai account settings.
- **LoRAs**: Supports common kohya, ComfyUI, and diffusers formats. Place them in the architecture's `lora/` folder to adjust strength from the generation screen. Once you settle on strengths for batch generation, enable **Fuse LoRA** in the **System** tab to eliminate per-step overhead.
- **Quantized models (lower memory)**: Supports common ComfyUI and Unsloth FP8 / INT8 / W4A8 `.safetensors` weights—place them in the matching component folder for automatic detection. Enable **Faster Quantized Models** in the **System** tab (W4A4 and FP8 models, and all models on Intel GPUs, also require `torch.compile`) for speed close to or faster than unquantized weights.
- **GGUF**: Diffusion models and text encoders can be `.gguf` files (Q2_K to Q8_0, IQ4). Place them in the matching component folder; they suit GPUs with less VRAM. For SDXL only the UNet can be a GGUF; select the split architecture. Turn on `torch.compile` for speed close to unquantized weights.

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

- **NVIDIA / AMD (Windows)**: Install the latest [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). NVIDIA does not require MSVC. On AMD, if MSVC is not found, a warning is logged and the bundled TinyCC is used; if compilation fails, install [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) with **Desktop development with C++**.
- **Intel (Windows)**: Install [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) with **Desktop development with C++**, and launch `start.bat` from **x64 Native Tools Command Prompt for VS**.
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
