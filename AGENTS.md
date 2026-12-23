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

Before finishing a change, run lint, format, and typecheck and fix what they report (Python config: root `ruff.toml`, 120 columns, `vendor/` excluded):

```sh
uvx ruff check --fix backend scripts  # from the repo root
uvx ruff format backend scripts
cd frontend && pnpm lint && pnpm exec tsc -b
```

## Dependencies & Pins

When adding or updating dependencies, always resolve the latest compatible version from the registry (e.g. via `uv add`, `pnpm add`, or `pnpm view` when constrained to a specific major line — never hardcode stale versions from memory). After changing dependencies, run `uv audit` in `backend/` and/or `pnpm audit` in `frontend/` and resolve any reported vulnerabilities.

Intentional version pins (do not blindly bump):

- **`@babel/core` & `@types/babel__core`**: keep on Babel 7; on Babel 8, `babel-plugin-react-compiler@1.0.0` skips components with destructured default props (`AssignmentPattern`). A build without `[react-compiler]` warnings shows a newer combination works.
- **`UV_VERSION` (`scripts/package.py`)**: pinned to `0.13.17` because `uv >= 0.14` rejects the `amdclang++` script in AMD's `rocm-sdk-core` wheel.
- **`INTEL_TORCH` (`backend/install_torch.py`)**: pinned to `2.14.1+xpu` because `2.15.0+xpu` crashes with `UR_RESULT_ERROR_DEVICE_LOST` on Arc Alchemist.
- **CI CPU PyTorch (`.github/workflows/ci.yml`)**: keep in sync with `backend/install_torch.py` when bumping torch versions.

## PyTorch, Triton & Processes

- `torch`, `torchvision`, and Triton are not in `uv.lock`; `install_torch.py` installs them per GPU vendor, one vendor per venv. **`uv sync` and `uv remove` delete them**: use `uv sync --inexact` or re-run `install_torch.py`. `uv run` and `uv add` are safe.
- `triton-windows` (NVIDIA / AMD) and `triton-xpu` (Intel) share the `triton/` package directory and cannot coexist.
- Triton may be missing or broken. `engine._triton_available()` compiles a test kernel at startup, because torch's `has_triton()` hides the real error; the result gates `torch.compile`, which `quant_matmul` needs for W4A4, FP8, and everything on Intel; INT8 and W3–W6A8 on NVIDIA / AMD also run without it, on comfy-kitchen's kernels. GTX 16 / RTX 20 are supported GPUs outside Triton's official support, so `torch.compile` may fail there.
- **Process isolation**: generation runs in a spawned child process (`worker_process.py`) because GPU work can hold the GIL for seconds. The server process must never import `torch` (`engine`, `pipelines`); pure-Python modules shared with the child live in `schemas`, `models`, and `tunable_log`.

## Frontend–Backend Contracts

- **API schema**: after changing FastAPI routes or schemas, regenerate `frontend/src/api/schema.d.ts` via `pnpm gen:api` against a running backend.
- **Live updates**: each visible tab holds one `/api/events` SSE stream (`events.py`); the frontend polls nothing. Jobs and downloads are diffed by the broadcaster, but handlers that change other data must call `events.invalidate(<query key>)` (or `events.post`) using keys defined in `frontend/src/api/queryKeys.ts`.
- **Shared bounds**: keep `GenerateParams` limits in `backend/better_diffusion_ui/models.py` aligned with `frontend/src/lib/generation.ts`. `backend/tests/test_frontend_contract.py` enforces query keys, bounds, and frontend/backend version sync.
- **UI text**: the backend reports progress as a `schemas.Phase` code plus `phase_args`, never text. Strings live in `frontend/src/locales/` (`en`, `ja`, `zh-CN`, `zh-TW`), and every key is needed in every language.

## Testing

Every test should catch a real bug someone could ship — avoid pointless tests rather than testing for the sake of coverage.

**Write tests for:**
- Bug fixes (a regression test that fails before the fix)
- Non-trivial logic, parsers, state transitions, or numerical code
- Auth or security logic
- Cross-file / frontend–backend sync contracts that fail silently on drift (e.g. `test_frontend_contract.py`)

**Do not test:**
- **External components**: third-party libraries or frameworks (`torch`, `diffusers`, `transformers`, `FastAPI`, `Pydantic`, `React`, Base UI, etc.) and live external services or APIs. Tiny synthetic models and FastAPI `TestClient` are fine when testing *our own* integration logic.
- **Hardcoded values**: constants, enums, default settings, static tables/mappings/lists, file lists, or fixed strings/messages — never duplicate a literal from code into a test just to assert equality (except cross-file sync checks above).
- **Low-risk or redundant code**: refactors, renames, formatting, config, simple glue/forwarding, removed code (never assert something was deleted), "was it called" checks, or behavior existing tests already cover.

**Rules:**
- Test behavior, not implementation; mock only external boundaries (network, external APIs, subprocesses, clock, filesystem).
- Prefer updating or extending an existing test over adding a redundant one, and group closely related cases together.
- Keep existing tests unless the tested feature itself was removed; never delete or weaken a test to make CI pass.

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

## Licensing

The project is Apache-2.0. Never copy, port, or transcribe code from GPL / AGPL / non-commercial sources; this includes one-line formulas and test expectations produced by running their code.

- Reading such code to explain a behavior difference is fine. Implement the fix from the original paper or a permissive source (MIT, BSD, Apache-2.0, e.g. `diffusers`, `transformers`), and name that source in the reply.
- If only a restricted-license source shows the behavior, report the difference and ask before implementing.
- Code adapted from a permissive source gets a row in `THIRD_PARTY_NOTICES.md`.

**Model auto-downloads:**
- Prefer official Hugging Face repos. If an official repo is gated, do **not** auto-download it.
- Other components (e.g. text encoders, VAEs) may use an ungated official source instead.
- Ask before adding quantized variants.
- Manual download sources not auto-downloaded may be listed in `README.md`.

## Packaging & Releases

```sh
uv run --no-project scripts/package.py  # all targets into build/; --target windows-x64 | linux-x64 | linux-arm64 for one
```

Pushing a `v<version>` tag makes CI create a draft GitHub release with all packages; the tag must match the version in both `backend/pyproject.toml` and `frontend/package.json`.

## Documentation

- Keep `README.md` and `README.en.md` in sync, concise, well-formatted, and prioritized for end users (avoid spec-sheet lists of every UI switch, sampler, internal quantization tag, or env var).
- Keep `AGENTS.md` minimal: put implementation details and local rationale in code comments, not here. Only update `AGENTS.md` when repo-wide policies, workflows, cross-stack contracts, or intentional version pins change.
