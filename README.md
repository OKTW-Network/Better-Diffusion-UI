# Better Diffusion UI

在本機執行圖片生成模型，提供手機也好用的網頁介面。

- `backend/`：FastAPI + diffusers + PyTorch（CUDA / ROCm / XPU），uv 管理
- `frontend/`：React + Vite + Tailwind + shadcn/ui（Base UI）+ TanStack Query，pnpm 管理
- `data/`（不進 git）：`models/` 模型元件與設定檔、`outputs/` 生成的 PNG（參數寫在 PNG metadata）

### 模型目錄結構（`data/models/`）

啟動時會自動建立 `data/models/<架構>/<元件>/` 資料夾，選擇各架構的內建預設權重後按下 Generate 就會自動下載缺少的 `.safetensors` 權重至對應資料夾；你也可以自行放入任何 `.safetensors` 檔案來替換任一元件。各元件資料夾內的 `config.json`（Text Encoder 資料夾另含 tokenizer 檔）會在首次使用該架構時自動下載，可直接修改：

- `data/models/sdxl/`：`checkpoint/`（SDXL 單檔 checkpoint）、`unet/`、`text_encoder/`（CLIP-L）、`text_encoder_2/`（CLIP-G）、`vae/`；SDXL 與 SDXL (Split) 共用
- `data/models/anima/`：`transformer/`、`text_encoder/`（Qwen3-0.6B，T5 tokenizer 在 `text_encoder/t5_tokenizer/`）、`vae/`（Qwen-Image VAE）
- `data/models/moss_image/`：`transformer/`、`text_encoder/`（Qwen3.5-9B）、`vae/`（FLUX.2 VAE）

支援架構：`SDXL`、`SDXL (Split)`、`Anima`、`MOSS-Image`。

支援的顯示卡：
- Windows + NVIDIA 顯示卡：Turing（GTX 16 / RTX 20 系列）以上（Compute Capability ≥ 7.5，CUDA 13.2，需驅動程式 ≥ 580，建議 R595 以上）
- Windows + AMD 顯示卡：範圍依 [AMD 官方 PyTorch 安裝文件](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)：RDNA3（gfx1100–1103）、RDNA3.5 APU（gfx1150–1153）、RDNA4（gfx1200、gfx1201）
- Windows + Intel 顯示卡：Arc A / B 系列獨立顯卡（Alchemist / Battlemage）與 Core Ultra 內顯（Meteor Lake / Arrow Lake / Lunar Lake / Panther Lake，PyTorch XPU，建議安裝最新 Intel 顯示卡驅動程式）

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

- `torch`（2.15.0）、`torchvision`（0.29.2）不在 `uv.lock` 裡，由 `install_torch.py` 依顯示卡從對應官方套件庫安裝：NVIDIA 使用 PyTorch 官方 CUDA 13.2 套件庫（`cu132`），AMD 照官方 Windows 指令從 AMD ROCm 10.2.0 套件庫安裝，Intel 使用 PyTorch 官方 XPU 套件庫（`xpu`）。其他套件都由 uv 從 PyPI 安裝。
- Triton：NVIDIA / AMD 安裝 `triton-windows`（`triton-windows` extra）；Intel 使用 XPU 版 torch 附帶的 `triton-xpu`。兩者都裝在同一個 `triton` 套件目錄，不能並存。
- 顯示卡會自動偵測，多顯卡預設優先順序為 NVIDIA > AMD > Intel；可用 `uv run --no-project install_torch.py --gpu nvidia`、`--gpu amd` 或 `--gpu intel` 手動指定，AMD 架構偵測錯誤或有多張 AMD 顯示卡時也可用 `ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201` 指定。
- **`uv sync`、`uv remove` 會移除 torch、torchvision、Triton**（只保留 lock 檔裡的套件），之後要重跑 `install_torch.py`，或改用 `uv sync --inexact`。`uv run`、`uv add` 不受影響。

## 測試

```sh
cd backend
uv run pytest                     # 單元測試
uv run python tests/smoke_api.py  # 對執行中的後端做端到端測試（用 GPU，需先放 SDXL .safetensors 至 data/models/sdxl/checkpoint/）
```

## 打包

產生 Windows x64 免安裝版（會自動建置 `frontend/dist` 並輸出至 `build/`）：

```sh
uv run --no-project scripts/package.py
```

輸出檔案在 `build/better-diffusion-ui-<version>-windows-x64.zip`（以及 `build/Better Diffusion UI/` 資料夾）。所有程式內容都放在 `app/` 內（包含 `app/backend/.venv/`），與使用者的 `data/` 和 `runtime/`（Python 3.14 與套件快取）分離，更新時只要替換 `app/`（以及有變動的根目錄 `.bat` 檔）即可保留模型與圖片。解壓縮後執行 `start.bat`（或 `start-lan.bat` 開放區網手機連線）即可啟動；首次執行會透過內附的 `app/bin/uv.exe` 自動偵測顯示卡，將 Python 3.14、套件與對應的 PyTorch 安裝到 `runtime/` 與 `app/backend/.venv/`，並啟動後端伺服器。
