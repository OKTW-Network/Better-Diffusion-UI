# Better Diffusion UI

在本機執行圖片生成模型，提供手機也好用的網頁介面。

- `backend/`：FastAPI + diffusers + PyTorch（ROCm），uv 管理
- `frontend/`：React + Vite + Tailwind + shadcn/ui（Base UI）+ TanStack Query，pnpm 管理
- `data/`（不進 git）：`models/` 模型快取、`outputs/` 生成的 PNG（參數寫在 PNG metadata）

目前支援 Windows + AMD 顯示卡（RDNA1 以後，完整清單見 `backend/install_torch.py`）。

## 開發

```sh
# 後端（http://127.0.0.1:8765，API 文件在 /docs）
cd backend
uv run --no-project --with rocm-bootstrap install_torch.py   # 安裝相依套件，並依顯示卡安裝 PyTorch
uv run better-diffusion-ui # 加 --host 0.0.0.0 讓手機連線（沒有驗證，只在信任的網路使用）

# 前端（http://localhost:5173，/api 會轉給後端）
cd frontend
pnpm install
pnpm dev
pnpm gen:api               # 後端 API 改了之後重新產生 src/api/schema.d.ts
```

發布時 `pnpm build`，後端會直接提供 `frontend/dist`，只需開一個 port。

### 顯示卡與 Python 套件

- torch 以外的套件全部由 uv 管理（`uv.lock`，來源都是 PyPI）。
- torch 不在 `uv.lock` 裡：`install_torch.py` 用 AMD 的 `rocm-bootstrap-detect` 偵測顯示卡架構，再從 AMD 套件庫（`stable.repo.amd.com/rocm/whl-next`）安裝 `torch[device-<架構>]`。版本由腳本裡的 `TORCH` 常數鎖定。
- **`uv sync` 和 `uv remove` 會把 torch 移除**（它們只保留 lock 檔裡的套件），之後要重跑 `install_torch.py`，或改用 `uv sync --inexact`。`uv run`、`uv add` 不會移除 torch，可以照常用。
- 偵測錯誤或有多張顯示卡時，用環境變數指定：`ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201`。

## 測試

```sh
cd backend
uv run pytest                        # 單元測試
uv run python tests/smoke_api.py     # 對執行中的後端做端到端測試（會用 GPU，下載小型測試模型）
```
