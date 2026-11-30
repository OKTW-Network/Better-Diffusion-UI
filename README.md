# Better Diffusion UI

在本機執行圖片生成模型，提供桌機與手機皆順手的網頁介面。

## 功能特色

- **多架構支援**：支援 `SDXL`、`SDXL (Split)`、`Anima`、`MOSS-Image`；SDXL 支援長提示詞與取樣器切換（`Euler a`、`Euler`、`DPM++ 2M Karras`）。
- **自動下載或自訂模型**：選擇預設權重後按下 Generate 會自動下載缺少的模型與設定檔（支援斷點續傳）；也可自行放入 `.safetensors` 檔案替換任一元件，包含 FP8 / INT8 / W4A8 等[量化模型](#量化模型)。
- **即時進度與預覽**：生成時即時顯示下載進度、生成步數與去噪預覽，可隨時取消。
- **桌機與手機皆好用**：支援深色／淺色模式、可收合／展開的懸浮提示詞列（`Ctrl + Enter` 觸發生成）、常用比例尺寸預設，並在重整頁面時保留當次設定。
- **歷史圖庫與參數還原**：生成的 PNG 內嵌生成參數（相容 A1111 格式）；點擊歷史圖片可開啟檢視器（支援鍵盤 `←` / `→` / `Esc`），一鍵套用單項或全部參數，右鍵可刪除圖片。
- **記憶體與效能調校**：可在 System 分頁調整 CPU Offload（`Off` / `Model` / `Sequential`）、VAE Tiling 與區塊大小、`torch.compile`、INT8 / FP8 Matmul（量化模型用）、`TunableOp`（NVIDIA / AMD）。

## 支援的顯示卡（Windows x64）

- **NVIDIA**：Turing（GTX 16 / RTX 20 系列）以上（Compute Capability ≥ 7.5），驅動程式 ≥ 580（建議 R595 以上）。
- **AMD**：RDNA3（`gfx1100`–`gfx1103`）、RDNA3.5 APU（`gfx1150`–`gfx1153`）、RDNA4（`gfx1200`、`gfx1201`），詳細清單依 [AMD 官方 PyTorch 文件](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)。
- **Intel**：Arc A / B 系列獨立顯卡（Alchemist / Battlemage）與 Core Ultra 內顯（Meteor Lake / Arrow Lake / Lunar Lake / Panther Lake，建議安裝最新 Intel 顯示卡驅動程式）。

多顯卡自動偵測優先順序為 **NVIDIA > AMD > Intel**。

## 快速開始

1. 將免安裝版壓縮檔解壓縮至剩餘空間充足的資料夾。
2. 執行啟動檔：
   - `start.bat`：僅供本機開啟（預設 <http://127.0.0.1:8765>）。
   - `start-lan.bat`：開放同一區網的手機或電腦連線（**沒有身分驗證，只在信任的網路使用**）。
   - 若要更換 port，可在命令提示字元加上 `--port`，例如 `start.bat --port 9000`。
3. 首次執行會自動偵測顯示卡並下載執行環境與 PyTorch（需網路連線，可能耗時數分鐘），完成後自動啟動伺服器；依終端機顯示的網址開啟瀏覽器即可使用。

## 更新與手動指定顯示卡

- **更新版本**：程式本體位於 `app/`，模型與圖片位於 `data/`。更新時只需替換 `app/`（以及有變動的 `.bat` 檔），即可保留所有模型與圖片；若移動程式資料夾位置，下次啟動也會自動重建環境。
- **手動指定顯示卡／重裝環境**：若有多張顯示卡或自動偵測失敗，可於命令提示字元執行：

```bat
setup.bat --gpu nvidia
setup.bat --gpu amd
setup.bat --gpu intel
```

若 AMD 架構偵測異常或有多張 AMD 顯示卡，可先指定架構再執行安裝：

```bat
set ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201
setup.bat --gpu amd
```

## 模型與輸出資料夾（`data/`）

啟動時會自動建立以下資料夾（若想改放其他磁碟，可設定環境變數 `BETTER_DIFFUSION_UI_DATA`）：

- `data/outputs/`：生成的 PNG 圖片（依日期分資料夾存放，生成參數內嵌於圖片中）
- `data/models/`：各架構的模型元件資料夾

選擇內建預設權重後按下 Generate 會自動下載缺少的 `.safetensors` 與設定檔；自行放入自訂 `.safetensors`（支援分片權重如 `*-00001-of-00004.safetensors`，介面清單只顯示第一片）後，點擊重新整理即可選用：

| 架構 | 目錄 | 元件資料夾 |
| --- | --- | --- |
| **SDXL** | `data/models/sdxl/` | `checkpoint/`（單檔 checkpoint）、`vae/`（選填） |
| **SDXL (Split)** | `data/models/sdxl/` | `unet/`、`text_encoder/`（CLIP-L）、`text_encoder_2/`（CLIP-G）、`vae/`（與 SDXL 共用目錄） |
| **Anima** | `data/models/anima/` | `transformer/`、`text_encoder/`（Qwen3-0.6B）、`vae/`（Qwen-Image VAE） |
| **MOSS-Image** | `data/models/moss_image/` | `transformer/`、`text_encoder/`（Qwen3.5-9B）、`vae/`（FLUX.2 VAE） |

## 量化模型

量化過的 `.safetensors` 放進對應的元件資料夾即可選用，任何元件（diffusion model、text encoder）都適用，格式會自動辨識。量化層會以量化狀態留在記憶體中、運算時才還原成 bf16 / fp16，因此能**減少 RAM 與 VRAM 用量，但生成速度會比 bf16 / fp16 慢**（每次運算都要還原權重，ConvRot 格式最明顯）。

建議同時開啟 System 分頁的 `torch.compile`，可讓量化模型接近 bf16 的速度。還可再開啟 **INT8 / FP8 Matmul**（需先開 `torch.compile`）：輸入也量化成 INT8 / FP8 並直接以低精度矩陣運算，不再還原權重，速度可能比 bf16 更快，但圖片會與原本略有差異。FP8 格式在 NVIDIA 需 RTX 40 系列以上、AMD 需 RDNA4（Intel 依驅動而定），不支援時自動改回還原權重；帶 zero point 的 INT8 層也一樣。

| 來源 | 支援的格式 |
| --- | --- |
| **ComfyUI**（每層帶 `comfy_quant` 標記） | `float8_e4m3fn`、`float8_e5m2`、`int8_tensorwise`（含 ConvRot）、`convrot_w4a4`、`asym_w4a8_int8`、`w3a8_int8`、`w5a8_int8`、`w6a8_int8` |
| **ComfyUI 舊版** | `scaled_fp8` 檔、`_quantization_metadata` 檔頭 |
| **Unsloth**（torchao 格式，例如 [`unsloth/MOSS-Image-SFT-FP8`](https://huggingface.co/unsloth/MOSS-Image-SFT-FP8)） | FP8、INT8、INT8-ConvRot（MOSS-Image 的 SFT / Base 與 text encoder 可直接從元件選單自動下載） |

不支援：

- `nvfp4`、`mxfp8`、其他 torchao 量化型別（例如 int4）：載入時會顯示錯誤。
- GGUF（`.gguf`）、bitsandbytes、compressed-tensors（vLLM / llm-compressor）等格式：無法使用。
- 沒有 scale 也沒有量化標記的純 FP8 檔可以載入，但會在載入時轉回 bf16 / fp16，不會節省記憶體。
