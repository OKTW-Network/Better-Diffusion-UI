# AGENTS.md

## Project Layout

- `backend/`: FastAPI + diffusers + PyTorch (CUDA / ROCm / XPU), Python >=3.14.11, managed with `uv`
- `frontend/`: React 19 + Vite + Tailwind CSS v4 + shadcn/ui (Base UI) + TanStack Query, managed with `pnpm`
- `scripts/`: portable packager (`package.py`) for Windows x64 / Linux x86_64 / Linux arm64 and release launchers (`release/`)
- `data/` (gitignored; override with `BETTER_DIFFUSION_UI_DATA`): models, outputs, settings, tokens, logs, caches. Model folders per architecture are listed in `README.md`.

## Development

```sh
cd backend
uv run --no-project install_torch.py  # detects GPU and installs deps + matching PyTorch
uv run better-diffusion-ui            # http://127.0.0.1:8765, API docs at /docs; serves frontend/dist if built
```

```sh
cd frontend
pnpm install
pnpm dev      # http://localhost:5173, proxies /api to the backend
pnpm gen:api  # regenerate src/api/schema.d.ts from a running backend
pnpm build
```

Before finishing a change, run lint and format and fix what they report (Python config: root `ruff.toml`, 120 columns, `vendor/` excluded):

```sh
uvx ruff check --fix backend scripts  # from the repo root
uvx ruff format backend scripts
cd frontend && pnpm lint && pnpm exec tsc -b
```

When adding or updating dependencies, always resolve the latest compatible version from the registry (e.g. via `uv add`, `pnpm add`, or `pnpm view` when constrained to a specific major line — never hardcode stale versions from memory). After changing dependencies, run `uv audit` in `backend/` and/or `pnpm audit` in `frontend/` and resolve any reported vulnerabilities.

Keep `@babel/core` (and `@types/babel__core`) on Babel 7: with Babel 8, `babel-plugin-react-compiler@1.0.0` skips components with destructured default props (`AssignmentPattern`). A build without `[react-compiler]` warnings shows a newer combination works.

## PyTorch & Triton

- `torch`, `torchvision` and Triton are not in `uv.lock`; `install_torch.py` installs them per GPU vendor, one vendor per venv. **`uv sync` and `uv remove` delete them**: use `uv sync --inexact` or re-run `install_torch.py`. `uv run` and `uv add` are safe.
- `triton-windows` (NVIDIA / AMD) and `triton-xpu` (Intel) share the `triton/` package directory and cannot coexist.
- Triton may be missing or broken. `engine._triton_available()` compiles a test kernel at startup, because torch's `has_triton()` hides the real error; the result gates `torch.compile` and INT8 / FP8 Matmul.
- GTX 16 / RTX 20 are supported GPUs but outside Triton's official support, so `torch.compile` may fail there.

## Backend Constraints

- **Processes**: generation runs in a spawned child process (`worker_process.py`) because GPU work can hold the GIL for seconds. The server process must never import torch (`engine`, `pipelines`); types shared with the child live in `schemas` and `models`. Only the server reads `settings.json`; the child gets a copy at startup and with each job.
- **Inference mode**: `engine.generate` runs loading, LoRA updates and generation under one `torch.inference_mode()`. Weights that require grad take another matmul path and give different images per offload mode. Code that mutates model tensors in place must run inside it.
- **Precision**: `auto` is bf16 wherever it runs, emulated or not, since newer models overflow to black images in fp16; it falls back to fp16 only if bf16 cannot run at all. Emulated bf16 only logs a warning, and never on XPU, where `is_bf16_supported(including_emulation=False)` answers `False` unless `ocloc` is installed. With `auto`, SDXL runs UNet and CLIP in fp16 unless the UNet weights are bf16.
- **Quantized layers** stay quantized in memory and are never mutated. LoRA applies to the dequantized weights, or to layer outputs with INT8 / FP8 Matmul. GGUF, bitsandbytes and compressed-tensors are unsupported.
- **Shortcuts**: on Windows only, a `.lnk` in a component folder stands in for the one model it points to, under the target's file name. `models.follow()` gives the target for reading weights; sidecars, covers and deletes stay in `data/models` and must never touch the target. Network targets are ignored, because Windows blocks for minutes on an offline share.
- **Krea 2** transformer weights are under Krea 2 Community License and must **not** be auto-downloaded (the HF repo is gated; a download the user starts from the Civitai browser counts as accepting the license and is allowed).
- **Civitai**: the API key stays on the server and must not follow redirects to the storage host. Only `.safetensors` files are accepted. Downloads have their own queue, never the GPU job worker.
- **Live updates**: each visible tab holds one `/api/events` SSE stream (`events.py`); the frontend polls nothing. Jobs and downloads are diffed by the broadcaster, but a handler that changes other data must call `events.invalidate(<query key>)` (or `events.post`) so other tabs refresh.
- **UI text**: the backend reports progress as a `schemas.Phase` code plus `phase_args`, never text. Strings live in `frontend/src/locales/`, and every key is needed in every language.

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

```sh
cd frontend
pnpm test                         # unit tests (node --test; not run in CI)
```

CI pins CPU torch to `install_torch.py`'s versions; bump both together.

## Packaging

```sh
uv run --no-project scripts/package.py  # all targets into build/; --target windows-x64 | linux-x64 | linux-arm64 for one
```

Pushing a `v<version>` tag makes CI create a draft GitHub release with all packages; the tag must match the version in `backend/pyproject.toml`.

## Documentation

- Keep `README.md` concise, well-formatted, and prioritized for end users (avoid spec-sheet lists of every UI switch, sampler, internal quantization tag, or env var).
- Put engineering details, internal specs, and agent-relevant constraints in `AGENTS.md` instead.
