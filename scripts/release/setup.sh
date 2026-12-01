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
    echo "找不到內附的 uv 執行檔：$UV" >&2
    exit 1
fi

MARKER="$APP/backend/.venv/.setup-complete"
if [ -f "$MARKER" ] && [ "$(cat "$MARKER")" != "$ROOT" ]; then
    echo "偵測到程式資料夾位置已變更，正在重建虛擬環境..."
    rm -rf "$APP/backend/.venv"
fi
rm -f "$MARKER"

echo "正在偵測顯示卡並安裝 Python 與 PyTorch，首次執行可能需要數分鐘..."
"$UV" run --no-project "$APP/backend/install_torch.py" "$@" || {
    code=$?
    echo
    echo "環境安裝失敗（錯誤代碼 $code）。" >&2
    echo "若自動偵測失敗，可手動指定顯示卡重試：" >&2
    echo "  ./setup.sh --gpu nvidia" >&2
    echo "  ./setup.sh --gpu amd" >&2
    echo "  ./setup.sh --gpu intel" >&2
    exit "$code"
}

printf '%s\n' "$ROOT" >"$MARKER"
