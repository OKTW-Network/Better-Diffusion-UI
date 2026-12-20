#!/bin/sh
set -u

ROOT=$(cd "$(dirname "$0")" && pwd)
APP="$ROOT/app"
export UV="$APP/bin/uv"
export BETTER_DIFFUSION_UI_DATA="${BETTER_DIFFUSION_UI_DATA:-$ROOT/data}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/runtime/python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/runtime/uv-cache}"
export UV_PYTHON_PREFERENCE="${UV_PYTHON_PREFERENCE:-only-managed}"

MARKER="$APP/backend/.venv/.setup-complete"
if [ ! -x "$APP/backend/.venv/bin/python" ] || [ ! -f "$MARKER" ] || [ "$(cat "$MARKER")" != "$ROOT" ]; then
    sh "$ROOT/setup.sh" "$@" || exit $?
fi

# Setting glibc's trim threshold (128 KiB in bytes) disables dynamic threshold growth
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export PYTHONMALLOC="${PYTHONMALLOC:-mimalloc}"

exec "$UV" run --no-sync --project "$APP/backend" better-diffusion-ui "$@"
