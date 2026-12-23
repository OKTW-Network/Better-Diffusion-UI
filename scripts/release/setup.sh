#!/bin/sh
set -u

ROOT=$(cd "$(dirname "$0")" && pwd)
APP="$ROOT/app"
export UV="$APP/bin/uv"
export BETTER_DIFFUSION_UI_DATA="${BETTER_DIFFUSION_UI_DATA:-$ROOT/data}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/runtime/python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/runtime/uv-cache}"
export UV_PYTHON_PREFERENCE="${UV_PYTHON_PREFERENCE:-only-managed}"

if [ ! -x "$UV" ]; then
    echo "Bundled uv executable not found: $UV" >&2
    exit 1
fi

MARKER="$APP/backend/.venv/.setup-complete"
if [ -f "$MARKER" ] && [ "$(cat "$MARKER")" != "$ROOT" ]; then
    echo "App folder location changed; rebuilding virtual environment..."
    rm -rf "$APP/backend/.venv"
fi
rm -f "$MARKER"

echo "Detecting GPU and installing Python and PyTorch. First run may take a few minutes..."
"$UV" run --no-project "$APP/backend/install_torch.py" "$@" || {
    code=$?
    echo
    echo "Environment setup failed (exit code $code)." >&2
    echo "If auto-detection failed, retry with an explicit GPU:" >&2
    echo "  ./setup.sh --gpu nvidia" >&2
    echo "  ./setup.sh --gpu amd" >&2
    echo "  ./setup.sh --gpu intel" >&2
    exit "$code"
}

printf '%s\n' "$ROOT" >"$MARKER"
