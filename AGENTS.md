# AGENTS.md

## Project Layout

- `backend/`: FastAPI + diffusers + PyTorch (CUDA / ROCm / XPU), Python 3.14, managed with `uv`
- `frontend/`: React 19 + Vite + Tailwind CSS v4 + shadcn/ui (Base UI) + TanStack Query, managed with `pnpm`; UI strings go through `react-i18next` (`src/i18n.ts`, one file per language in `src/locales/`, typed against `en.ts` so a missing key fails `tsc`; the backend reports job progress as a `models.Phase` code plus `phase_args`, never text, and `phaseText` in `i18n.ts` renders each code)
- `scripts/`: Windows x64 / Linux x86_64 portable packager (`package.py`) and release launchers (`release/`: `.bat` and `.sh`)
- `data/` (gitignored; override path with `BETTER_DIFFUSION_UI_DATA`): `models/` (weights and auto-downloaded tokenizers, e.g. `anima/text_encoder/t5_tokenizer/`; model configs are built into `pipelines/`), `outputs/` (PNGs with A1111 `parameters` + `better_diffusion_ui` JSON metadata), `settings.json`, `tags/danbooru.json` (top 20k Danbooru tags by post count for prompt autocomplete, fetched by `tags.py` on first use at 1 page per second with backoff retries on 429, and only refetched from the UI's refresh button; the autocomplete and comma-spacing switches live in the browser's localStorage), `civitai_token` (Civitai API key; `/api/civitai` only reports whether it is set), `token` (access token generated on first start; the console prints `/#token=...` plus a QR code when not bound to loopback; the frontend posts it to `/api/auth` for the cookie `auth.TokenMiddleware` requires on `/api/*`), `logs/` (`latest.log` + `previous.log`, rotated at startup), `tunableop/` (TunableOp results, one file per torch / BLAS / GPU arch validator hash), `.hf_cache/` (HF cache such as TAESD preview decoders)

## Development

Backend (`http://127.0.0.1:8765`, OpenAPI docs at `/docs`):

```sh
cd backend
uv run --no-project install_torch.py  # detects GPU and installs deps + matching PyTorch
uv run better-diffusion-ui            # accepts --host (e.g. 0.0.0.0 for LAN) and --port
```

Frontend (`http://localhost:5173`, proxies `/api` to backend and listens on LAN):

```sh
cd frontend
pnpm install
pnpm dev
pnpm gen:api  # regenerate src/api/schema.d.ts from a running backend
pnpm lint     # oxlint
pnpm build    # tsc -b && vite build (also emits precompressed .br/.gz assets served by FastAPI)
```

When `frontend/dist` exists, FastAPI serves it directly on the single backend port with Brotli/Gzip precompressed asset support.

Before finishing a change, run lint and format and fix what they report (Python config: root `ruff.toml`, 120 columns, `vendor/` excluded):

```sh
uvx ruff check --fix backend scripts  # from the repo root
uvx ruff format backend scripts
cd frontend && pnpm lint && pnpm exec tsc -b
```

When adding or updating dependencies, always resolve the latest compatible version from the registry (e.g. via `uv add`, `pnpm add`, or `pnpm view` when constrained to a specific major line — never hardcode stale versions from memory). After changing dependencies, run `uv audit` in `backend/` and/or `pnpm audit` in `frontend/` and resolve any reported vulnerabilities.

## PyTorch & Triton Installation

- `torch` and `torchvision` are excluded from `uv.lock` (blocked via `override-dependencies` in `backend/pyproject.toml`) and installed per GPU vendor by `backend/install_torch.py`:
  - NVIDIA: PyTorch CUDA 13.2 (`cu132`) + `triton-windows` extra
  - AMD: AMD ROCm 10.2.0 (`whl-next`) + `triton-windows` extra
  - Intel: PyTorch XPU (`xpu`, pinned to `2.14.1+xpu` to avoid Arc Alchemist crash) + bundled `triton-xpu`
- `triton-windows` and `triton-xpu` share the `triton/` package directory and cannot coexist.
- Linux / WSL2: the same vendor indexes ship Linux wheels and torch pulls its own Triton (the `triton-windows` extra is a no-op there); Triton needs gcc/clang, which `main.triton_without_c_compiler()` warns about. Intel is detected via `/sys/class/drm`. WSL2 exposes GPUs only through `/dev/dxg` (no DRM/KFD sysfs): AMD falls back to the Windows driver's `clinfo.exe` via interop, NVIDIA's `nvidia-smi` is found at `/usr/lib/wsl/lib/`, and Intel needs `--gpu intel`.
- `--no-triton` skips the Triton extra and uninstalls any Triton package; at runtime `engine._triton_available()` (a tiny test kernel compiled and run on the selected device at startup; anything but a missing package logs the full traceback, since torch's `has_triton()` and fla, which only warns "Triton is not supported on current platform", swallow the real error) gates torch.compile / INT8-FP8 matmul and is exposed as `triton` in `/api/health` so the UI disables those switches. `flash-linear-attention` (used by transformers for linear-attention models, e.g. MOSS-Image's Qwen3.5 text encoder) also runs Triton kernels regardless of torch.compile, and transformers silently falls back to its PyTorch reference implementation when `import fla` fails without Triton.
- One vendor per venv, so only that vendor's GPUs are usable. Within it, `settings.device_index` (null = discrete GPU with the most memory, since an APU / iGPU may enumerate first) picks the device; `engine.generate` runs under `torch.accelerator.device_index` so indexless `"cuda"` / `"xpu"` follows it. `engine._pin_triton_backend()` sets `TRITON_DEFAULT_BACKEND` to the torch build's vendor, otherwise Triton fails with "2 active drivers" when it sees two vendors (e.g. Intel + NVIDIA under WSL2).
- Override GPU detection with `--gpu nvidia|amd|intel` (auto priority: NVIDIA > AMD > Intel) or `ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201`.
- Supported GPUs: NVIDIA Turing+ (Compute Capability ≥ 7.5, driver ≥ 580, R595+ recommended); AMD RDNA3 (`gfx1100`–`gfx1103`), RDNA3.5 APU (`gfx1150`–`gfx1153`), RDNA4 (`gfx1200`, `gfx1201`); Intel Arc A/B discrete GPUs and Core Ultra iGPUs.
- Triton NVIDIA arch support: upstream Triton 3.3+ (`triton-lang/triton#5066`; PyTorch 2.15 pairs with Triton 3.9) officially requires Compute Capability ≥ 8.0 (Ampere / RTX 30+) across Windows and Linux; Turing (`sm_75`, GTX 16 / RTX 20) is outside official support (`tl.dot` lowers to scalar FMA and some kernels / `torch.compile` may fail or lose acceleration, though simple kernels like `_triton_works` can still pass).
- Windows Triton compilers: NVIDIA/AMD `triton-windows` requires VC++ Redistributable 2015–2022 (`libtriton`). NVIDIA bundles TinyCC + minimal CUDA toolchain (no MSVC/CUDA Toolkit needed). AMD defaults to ROCm's `clang-cl` with auto-detected MSVC + Windows SDK headers (no Developer Command Prompt needed), falls back to TinyCC with a warning if missing, and unconditionally honors an explicit `CC` env var. Intel `triton-xpu` requires `cl.exe` on `PATH` (e.g. x64 Native Tools Command Prompt / `vcvars64.bat`). Triton / TorchInductor caches live in `~/.triton/cache/` (`%USERPROFILE%\.triton\cache\`) and `/tmp/torchinductor_<user>/` (`%TEMP%\torchinductor_<user>\`).
- Windows long-path check: install and startup check `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled` and warn if disabled.
- GPU visibility / ordering before PyTorch init: `CUDA_VISIBLE_DEVICES` (plus `CUDA_DEVICE_ORDER=PCI_BUS_ID` to match `nvidia-smi` order), `HIP_VISIBLE_DEVICES`, and `ONEAPI_DEVICE_SELECTOR` hide devices and renumber indices from 0.
- **`uv sync` and `uv remove` remove `torch`, `torchvision`, and Triton** (keeping only locked packages). Re-run `install_torch.py` afterward, or use `uv sync --inexact`. `uv run` and `uv add` are unaffected.

## Architectures, LoRA & Quantization

- **Architectures & `data/models/` layout** (supports sharded `*-00001-of-00004.safetensors`; UI lists only the first shard):
  - `SDXL` / `SDXL (Split)` (`sdxl/`): `checkpoint/` or split `unet/`, `text_encoder/` (CLIP-L), `text_encoder_2/` (CLIP-G), `vae/`, `lora/`; supports long prompts.
  - `Anima` (`anima/`): `transformer/`, `text_encoder/` (Qwen3-0.6B), `vae/` (Qwen-Image VAE), `lora/`.
  - `Anima 3.8B` (`anima_3_8b/`): `transformer/`, `text_encoder_2/` (Qwen3.5-4B), `lora/`; reuses `anima/`'s `text_encoder/` and `vae/`.
  - `MOSS-Image` (`moss_image/`): `transformer/`, `text_encoder/` (Qwen3.5-9B), `vae/` (FLUX.2 VAE), `lora/`.
  - `Krea 2 Raw` / `Turbo` (`krea2/`): `transformer/`, `text_encoder/` (Qwen3-VL-4B), `vae/` (Qwen-Image VAE), `lora/`. Transformer weights are under Krea 2 Community License and must **not** be auto-downloaded (the HF repo is gated; a download the user starts from the Civitai browser counts as accepting the license and is allowed); text encoder and VAE are Apache-2.0 and auto-download (quantized `Comfy-Org/Krea-2` text encoders are also supported). Raw computes shift from resolution; Turbo defaults to 8 steps, CFG 1 (no negative prompt).
- **Model library & Civitai** (`library.py`, `civitai.py`, UI in `ModelLibrary.tsx` / `CivitaiBrowser.tsx`):
  - Each weight gets a `<stem>.bdui.json` sidecar (own format: cached SHA-256 keyed on size + mtime, Civitai ref, trigger words, preferred LoRA strength, notes) and a `<stem>.preview.<ext>` cover; the `.preview.*` name is the A1111 / Forge / ComfyUI convention, so existing covers show up. Covers are re-encoded to WebP ≤ 512 px. Shard sets get no hash (Civitai never hosts them).
  - Identify = SHA-256 → `GET /api/v1/model-versions/by-hash/{hash}`. Search proxies `/api/v1/models` so the key stays on the server.
  - `civitai.BASE_MODELS` maps Civitai `baseModel` names to architectures; `target_folders` turns type + base model into allowed folders (Anima lists both `anima` and `anima_3_8b`, the user picks). Only `SafeTensor` files are offered or accepted.
  - Downloads run on their own queue (never the GPU job worker), stage in a hidden `.civitai_dl_<file id>_<name>.part` that resumes with `Range` (kept on error and on server shutdown, deleted on cancel), verify Civitai's SHA-256, and send the key as an unredirected header so it never reaches the signed storage URL. Many files return 401 without a key.
- **RGBA VAEs**: every architecture's VAE loader reads image channels from the weights (`common.vae_image_channels`: `encoder.conv_in` / `decoder.conv_out`), so a 4-channel VAE decodes straight RGB + alpha into RGBA PNGs with no other code path involved.
- **Generation process** (`generation.py`): jobs run `engine.generate` in a `spawn`ed child process, because GPU work (TunableOp, torch.compile) can hold the GIL for seconds and stalled every HTTP request. The server process never imports torch (`engine`, `pipelines`); the types it shares with the child (`GenerateParams`, `DeviceInfo`, `GpuInfo`) live in `models`. `/api/health` answers from `DeviceInfo` the child probes once per GPU index (the selected one at startup, others when first selected). Only the server reads `settings.json`: it sends the child a copy at startup and with each job, which the child `settings.pin`s. A crashed child fails its job and is restarted for the next one.
- **Generation & system behavior**: `CPU Random` (default on) generates initial noise on CPU for cross-GPU seed reproducibility; samplers and schedules are in `pipelines/schedulers.py`; System tab exposes CPU offload (`off` / `model` / `group` / `sequential`), VAE tiling & tile size, `torch.compile`, INT8 / FP8 Matmul, `TunableOp` (NVIDIA / AMD), `Fuse LoRA`, `fast_safetensors` (parallel safetensors loading via `fastsafetensors`, default on), and `GPU`. On native-`bf16` GPUs (`engine._dtype()` = `bf16`), SDXL runs UNet and CLIP in `fp16` unless UNet weights are `bf16` (`sdxl._denoiser_dtype`), while keeping the VAE in `bf16` (`sdxl._wrap_vae_decode_cast`) to avoid fp16 overflow and `force_upcast` to fp32. `engine.generate` runs model loading, LoRA strength updates, and generation under one `torch.inference_mode()` (thread-local, so it wraps the worker thread's call), so all weights are inference tensors: weights that require grad make `matmul` fold strided inputs into a different GEMM, which made offload `off` give other images than the offload modes; code mutating model tensors in place must run inside it.
- **LoRA** (`pipelines/lora.py`):
  - Formats: kohya, ComfyUI, diffusers / peft `.safetensors` (Krea 2 also supports bias diff `diff_b` and AI-Toolkit format).
  - Default applies LoRA per step (strength changes do not reload the model); **Fuse LoRA** merges into weights at load time (no per-step cost, strength changes reload).
  - Quantized layers are never mutated: LoRA applies to dequantized weights per step, or to layer outputs when INT8 / FP8 Matmul is active; Fuse LoRA uses the same path with strength fixed at load time.
- **Quantization** (`pipelines/quant.py`):
  - Auto-detected on any component (diffusion model or text encoder). Layers stay quantized in memory and dequantize to bf16 / fp16 per op unless **INT8 / FP8 Matmul** is enabled (requires `torch.compile`; FP8 matmul needs NVIDIA RTX 40+ or AMD RDNA4, otherwise falls back to dequantize; INT8 with zero point also falls back).
  - Supported: ComfyUI `comfy_quant` (`float8_e4m3fn`, `float8_e5m2`, `int8_tensorwise` incl. ConvRot, `convrot_w4a4`, `asym_w4a8_int8`, `w3a8_int8`, `w5a8_int8`, `w6a8_int8`, `mxfp8`, `nvfp4` — `mxfp8` and `nvfp4` always dequantize without INT8 / FP8 Matmul), legacy ComfyUI (`scaled_fp8`, `_quantization_metadata`), Unsloth / torchao (FP8, INT8, INT8-ConvRot).
  - Unsupported: other torchao types (e.g. int4 — errors on load), GGUF, bitsandbytes, compressed-tensors. Unscaled 2D FP8 weights without metadata stay FP8 via `QuantWeight` (dequantized per forward) in Krea 2's transformer and Anima 3.8B's Qwen3.5-4B `text_encoder_2`, and upcast to bf16 / fp16 in other components.

## Licensing

The project is Apache-2.0. Never copy, port, or transcribe code from GPL / AGPL / non-commercial sources, above all ComfyUI (`comfyanonymous/ComfyUI`, `Comfy-Org/ComfyUI`, GPL-3.0); this includes one-line formulas and test expectations produced by running its code.

- Reading such code to explain a behavior difference is fine. Implement the fix from the original paper or a permissive source (MIT, BSD, Apache-2.0, e.g. diffusers, transformers, `Comfy-Org/comfy-kitchen`), and name that source in the reply.
- If only a GPL source shows the behavior, report the difference and ask before implementing.
- Code adapted from a permissive source gets a row in `THIRD_PARTY_NOTICES.md`.

## Testing

Lazy about test count, never about risk. A test must catch a bug someone would actually ship.

**Add one small test when the change has:**
- A branch, loop, or parser
- Money, time, auth, or security logic
- A bug fix (one regression test that fails before the fix)

**Skip tests for:**
- Refactors, renames, formatting, config, or glue code with no logic
- Removed code. Don't write tests asserting something was deleted or no longer exists
- Constants, enums, or static values
- Trivial code, framework behavior, or "was it called" checks
- Anything existing tests already cover. Update those instead of adding new ones

**Rules:**
- Test behavior, not implementation
- Mock only external boundaries (network, DB, time, filesystem)
- Never delete or weaken existing tests to make CI pass

**Commands:**

```sh
cd backend
uv run pytest                     # unit tests
uv run python tests/smoke_api.py  # GPU end-to-end test against a running backend (runs every architecture with local .safetensors ready in data/models/; requires at least one)
```

CI (`.github/workflows/ci.yml`, Ubuntu) runs three parallel jobs: pytest against CPU torch pinned to `install_torch.py`'s versions (bump both together), `pnpm lint`, and `scripts/package.py`, which uploads both release archives as artifacts.

## Packaging

Build the portable releases (runs `pnpm build` once, then per target bundles uv, backend source, `frontend/dist`, launchers, and end-user `README.txt` into `build/<target>/Better Diffusion UI/` plus `build/better-diffusion-ui-<version>-windows-x64.zip` / `-linux-x64.tar.gz`):

```sh
uv run --no-project scripts/package.py                      # both targets
uv run --no-project scripts/package.py --target linux-x64   # repeatable; windows-x64 | linux-x64
```

- Both targets download the latest official uv release (`/releases/latest` redirect, SHA-256 verified, cached in `build/cache/uv/<version>/`, older versions pruned on download; CI caches that directory keyed on the version), so any host can build either.
- Launchers and the end-user readme (`scripts/release/README-<target>.txt`, copied as `README.txt`) are written as `.bat` / CRLF for `windows-x64` and `.sh` / LF for `linux-x64`; the tarball sets `0755` on `.sh` / `app/bin/uv` since Windows has no exec bits.

## Documentation

- Keep `README.md` concise, well-formatted, and prioritized for end users (avoid spec-sheet lists of every UI switch, sampler, internal quantization tag, or env var).
- Put engineering details, internal specs, and agent-relevant constraints in `AGENTS.md` instead.
