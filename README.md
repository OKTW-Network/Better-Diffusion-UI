# Better Diffusion UI

在本機執行圖片生成模型，提供手機也好用的網頁介面。

- `backend/`：FastAPI + diffusers + PyTorch（ROCm），uv 管理
- `frontend/`：React + Vite + Tailwind + shadcn/ui（Base UI）+ TanStack Query，pnpm 管理
- `data/`（不進 git）：`models/` 模型快取、`outputs/` 生成的 PNG（參數寫在 PNG metadata）

支援 Windows + AMD 顯示卡，範圍依 [AMD 官方 PyTorch 安裝文件](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)：RDNA3（gfx1100–1103）、RDNA3.5 APU（gfx1150–1153）、RDNA4（gfx1200、gfx1201）。

模型只接受 safetensors 格式；只有 `.bin`（pickle）權重的模型會拒絕載入，因為 pickle 載入時可以執行任意程式碼。

## 開發

後端（<http://127.0.0.1:8765>，API 文件在 `/docs`）：

```sh
cd backend
uv run --no-project --with rocm-bootstrap install_torch.py  # 安裝相依套件與符合顯示卡的 PyTorch
uv run better-diffusion-ui  # 加 --host 0.0.0.0 讓手機連線（沒有驗證，只在信任的網路使用）
```

前端（<http://localhost:5173>，`/api` 會轉給後端）：

```sh
cd frontend
pnpm install
pnpm dev
pnpm gen:api  # 後端 API 改了之後重新產生 src/api/schema.d.ts
```

發布時 `pnpm build`，後端會直接提供 `frontend/dist`，只需開一個 port。

### PyTorch 安裝

- torch、torchvision 不在 `uv.lock` 裡，由 `install_torch.py` 照官方文件的 Windows 指令從 AMD 套件庫安裝（版本鎖在腳本的 `TORCH`、`TORCHVISION`）。其他套件都由 uv 從 PyPI 安裝。
- 顯示卡架構自動偵測；偵測錯誤或有多張顯示卡時用 `ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201` 指定。
- **`uv sync`、`uv remove` 會移除 torch、torchvision**（只保留 lock 檔裡的套件），之後要重跑 `install_torch.py`，或改用 `uv sync --inexact`。`uv run`、`uv add` 不受影響。

## 測試

```sh
cd backend
uv run pytest                     # 單元測試
uv run python tests/smoke_api.py  # 對執行中的後端做端到端測試（用 GPU，會下載小型測試模型）
```
