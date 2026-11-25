# Better Diffusion UI

在本機執行圖片生成模型，提供手機也好用的網頁介面。

- `backend/`：FastAPI + diffusers + PyTorch（CUDA / ROCm），uv 管理
- `frontend/`：React + Vite + Tailwind + shadcn/ui（Base UI）+ TanStack Query，pnpm 管理
- `data/`（不進 git）：`models/` 模型快取、`outputs/` 生成的 PNG（參數寫在 PNG metadata）

支援的顯示卡：
- Windows + NVIDIA 顯示卡：Turing（GTX 16 / RTX 20 系列）以上（Compute Capability ≥ 7.5，CUDA 13.2，需驅動程式 ≥ 580，建議 R595 以上）
- Windows + AMD 顯示卡：範圍依 [AMD 官方 PyTorch 安裝文件](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)：RDNA3（gfx1100–1103）、RDNA3.5 APU（gfx1150–1153）、RDNA4（gfx1200、gfx1201）

模型只接受 safetensors 格式；只有 `.bin`（pickle）權重的模型會拒絕載入，因為 pickle 載入時可以執行任意程式碼。

## 開發

後端（<http://127.0.0.1:8765>，API 文件在 `/docs`）：

```sh
cd backend
uv run --no-project install_torch.py  # 自動偵測顯示卡，安裝相依套件與對應的 PyTorch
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

- `torch`（2.15.0）、`torchvision`（0.29.2）不在 `uv.lock` 裡，由 `install_torch.py` 依顯示卡從對應官方套件庫安裝：NVIDIA 使用 PyTorch 官方 CUDA 13.2 套件庫（`cu132`），AMD 照官方 Windows 指令從 AMD ROCm 10.2.0 套件庫安裝。其他套件都由 uv 從 PyPI 安裝。
- 顯示卡會自動偵測，雙顯卡（例如 AMD APU + NVIDIA 獨立顯卡）預設優先選擇 NVIDIA；可用 `uv run --no-project install_torch.py --gpu nvidia` 或 `--gpu amd` 手動指定，AMD 架構偵測錯誤或有多張 AMD 顯示卡時也可用 `ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201` 指定。
- **`uv sync`、`uv remove` 會移除 torch、torchvision**（只保留 lock 檔裡的套件），之後要重跑 `install_torch.py`，或改用 `uv sync --inexact`。`uv run`、`uv add` 不受影響。

## 測試

```sh
cd backend
uv run pytest                     # 單元測試
uv run python tests/smoke_api.py  # 對執行中的後端做端到端測試（用 GPU，會下載小型測試模型）
```
