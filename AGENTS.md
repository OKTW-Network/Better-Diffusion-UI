# AGENTS.md

## Project Layout

- `backend/`: FastAPI + diffusers + PyTorch (CUDA / ROCm / XPU), Python 3.14, managed with `uv`
- `frontend/`: React 19 + Vite + Tailwind CSS v4 + shadcn/ui (Base UI) + TanStack Query, managed with `pnpm`
- `scripts/`: Windows x64 / Linux x86_64 portable packager (`package.py`) and release launchers (`release/`: `.bat` and `.sh`)
- `data/` (gitignored; override path with `BETTER_DIFFUSION_UI_DATA`): `models/` (weights and auto-downloaded tokenizers, e.g. `anima/text_encoder/t5_tokenizer/`; model configs are built into `pipelines/`), `outputs/` (PNGs with A1111 `parameters` + `better_diffusion_ui` JSON metadata), `settings.json`, `token` (access token generated on first start; the console prints `/#token=...` plus a QR code when not bound to loopback; the frontend posts it to `/api/auth` for the cookie `auth.TokenMiddleware` requires on `/api/*`), `logs/` (`latest.log` + `previous.log`, rotated at startup), `tunableop/` (TunableOp results, one file per torch / BLAS / GPU arch validator hash), `.hf_cache/` (HF cache such as TAESD preview decoders)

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
- **`uv sync` and `uv remove` remove `torch`, `torchvision`, and Triton** (keeping only locked packages). Re-run `install_torch.py` afterward, or use `uv sync --inexact`. `uv run` and `uv add` are unaffected.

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
