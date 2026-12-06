<img width="960" height="200" alt="AI Slop" src="https://github.com/user-attachments/assets/3df91fd6-429a-471a-ad0d-cad65281040c" />

# Better Diffusion UI

在本機執行圖片生成模型，提供桌機與手機皆順手的網頁介面。

![Better Diffusion UI 介面截圖](docs/app-screenshot.webp)

## 功能特色

- **多架構支援**：支援 `SDXL`、`SDXL (Split)`、`Anima`、`Anima 3.8B`、`MOSS-Image`、`Krea 2 Raw`、`Krea 2 Turbo`；SDXL 支援長提示詞。各架構可選用多種取樣器（例如 `Euler a`、`DPM++ 2M SDE`、`ER SDE`、`UniPC`、`LCM`），並可依架構另外指定排程類型（`Karras`、`Exponential`、`Beta` 等）。
- **自動下載或自訂模型**：選擇預設權重後按下 Generate 會自動下載缺少的模型與設定檔（支援斷點續傳）；也可自行放入 `.safetensors` 檔案替換任一元件，包含 FP8 / INT8 / W4A8 等[量化模型](#量化模型)。
- **即時進度與預覽**：生成時即時顯示下載進度、`torch.compile` / TunableOp 編譯進度、生成步數與去噪預覽，可隨時取消。
- **桌機與手機皆好用**：支援深色／淺色模式、可收合／展開的懸浮提示詞列（`Ctrl + Enter` 觸發生成）、常用比例尺寸預設，並在重整頁面時保留當次設定。
- **歷史圖庫與參數還原**：生成的 PNG 內嵌生成參數（相容 A1111 格式）；點擊歷史圖片可開啟檢視器（支援鍵盤 `←` / `→` / `Esc`），一鍵套用單項或全部參數，右鍵可刪除圖片。
- **記憶體與效能調校**：可在 System 分頁調整 CPU Offload（`Off` / `Model` / `Group` / `Sequential`）、VAE Tiling 與區塊大小、`torch.compile`、INT8 / FP8 Matmul（量化模型用）、`TunableOp`（NVIDIA / AMD）。
- **可重現的 seed**：System 分頁的 `CPU Random`（預設開啟）會在 CPU 上產生初始雜訊，同一個 seed 換顯示卡也能生成相同構圖。

## 支援的顯示卡（Windows x64；Linux x86_64 / WSL2 見[下方說明](#linux--wsl2)）

- **NVIDIA**：Turing（GTX 16 / RTX 20 系列）以上（Compute Capability ≥ 7.5），驅動程式 ≥ 580（建議 R595 以上）。
- **AMD**：RDNA3（`gfx1100`–`gfx1103`）、RDNA3.5 APU（`gfx1150`–`gfx1153`）、RDNA4（`gfx1200`、`gfx1201`），詳細清單依 [AMD 官方 PyTorch 文件](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)。
- **Intel**：Arc A / B 系列獨立顯卡（Alchemist / Battlemage）與 Core Ultra 內顯（Meteor Lake / Arrow Lake / Lunar Lake / Panther Lake，建議安裝最新 Intel 顯示卡驅動程式），詳細需求依 [Intel 官方 PyTorch 文件](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html)。

多顯卡自動偵測優先順序為 **NVIDIA > AMD > Intel**。

## 快速開始

1. 從最新 [CI](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml?query=branch%3Amain+is%3Asuccess) 的 Artifacts 下載免安裝版（需登入 GitHub），解壓縮至剩餘空間充足的資料夾（Linux / WSL2 見[下方說明](#linux--wsl2)）。
2. 執行啟動檔：
   - `start.bat`：僅供本機開啟（預設 <http://127.0.0.1:8765>）。
   - `start-lan.bat`：開放同一區網的手機或電腦連線，終端機會顯示 QR Code 方便手機掃描。
   - 若要更換 port，可在命令提示字元加上 `--port`，例如 `start.bat --port 9000`。
3. 首次執行會自動下載執行環境與 PyTorch（可能耗時數分鐘），完成後開啟終端機顯示的網址即可使用。

網址內含存取 token（存放於 `data/token`，刪除後重新啟動即換新），瀏覽器開啟一次後會記住登入狀態；若出現 Sign in 畫面，貼上 `data/token` 的內容即可登入。

Python、套件、模型、圖片與設定都只存在這個資料夾內，不會安裝到系統，刪除資料夾即完全移除（`torch.compile` 的[編譯快取](#triton)除外）。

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

### 多張顯示卡

一套環境只會安裝一家廠商的 PyTorch（NVIDIA、AMD 或 Intel），所以只能使用該廠商的顯示卡；要換用其他廠商的卡，請用上方的 `setup.bat --gpu` 重新安裝。

同一廠商有多張卡時（例如 AMD APU 加 AMD 獨顯，或 Intel Core Ultra 內顯加 Arc 獨顯），可在 System 分頁的 **GPU** 選擇要使用哪一張，換卡後下一張圖會重新載入模型。預設的 Auto 會選記憶體最大的獨立顯卡。啟動時終端機會列出偵測到的所有顯示卡，並以 `*` 標示使用中的那張。

若需要在 PyTorch 啟動前就隱藏某些顯示卡（例如某張卡會讓程式出錯，或想讓另一個程式獨佔），可在執行 `start.bat` 前設定以下環境變數，只留下指定的卡；設定後卡的編號會重新從 0 開始：

| 廠商 | 環境變數 | 範例（只使用第 2 張卡） |
|---|---|---|
| NVIDIA | `CUDA_VISIBLE_DEVICES` | `set CUDA_VISIBLE_DEVICES=1` |
| AMD | `HIP_VISIBLE_DEVICES` | `set HIP_VISIBLE_DEVICES=1` |
| Intel | `ONEAPI_DEVICE_SELECTOR` | `set ONEAPI_DEVICE_SELECTOR=level_zero:1` |

NVIDIA 的編號預設是由快到慢排序，和 `nvidia-smi` 的順序可能不同；想改用 `nvidia-smi` 的順序，可再加上 `set CUDA_DEVICE_ORDER=PCI_BUS_ID`。Linux / WSL2 寫在指令前即可，例如 `CUDA_VISIBLE_DEVICES=1 ./start.sh`。

同時有不同廠商的顯示卡時，Triton 會被固定為已安裝的那一家，避免出現 `2 active drivers` 錯誤；如需手動指定，可設定 `TRITON_DEFAULT_BACKEND`（`nvidia`、`amd` 或 `intel`）。

## Windows 長路徑支援

PyTorch 相關套件的路徑超過 260 字元，安裝與每次啟動時會檢查 Windows 長路徑支援，未啟用時會顯示警告，可能導致安裝或載入失敗。請以系統管理員身分開啟命令提示字元執行：

```bat
reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f
```

## Linux / WSL2

Linux（x86_64）與 WSL2 使用 `linux-x64.tar.gz` 免安裝版，用法與 Windows 版相同，只是改用 `.sh` 啟動檔。Triton 需要 C 編譯器（gcc 或 clang），請先安裝：

```sh
sudo apt install build-essential          # Debian / Ubuntu；不想裝可在 setup.sh 加 --no-triton
tar -xzf better-diffusion-ui-<版本>-linux-x64.tar.gz
cd "Better Diffusion UI"
./start.sh                                # 開放區網連線改用 ./start-lan.sh，更換 port 加 --port
./setup.sh --gpu amd                      # 手動指定顯示卡／重裝環境（nvidia|amd|intel、--no-triton）
ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201 ./setup.sh --gpu amd
```

從原始碼執行則需 [uv](https://docs.astral.sh/uv/)、Node.js 與 [pnpm](https://pnpm.io/)：先在 `frontend/` 執行 `pnpm install && pnpm build`，再於 `backend/` 執行 `uv run --no-project install_torch.py` 與 `uv run better-diffusion-ui`。

WSL2 注意事項：

- **NVIDIA**：只需在 Windows 安裝顯示卡驅動，WSL 內不要另外安裝 Linux 驅動；`/usr/lib/wsl/lib/nvidia-smi` 會自動偵測。
- **AMD**：WSL2 透過 `/dev/dxg` 使用 GPU，沒有 `/sys/class/kfd`；安裝程式會改透過 WSL interop 執行 Windows 驅動附帶的 `clinfo.exe` 偵測架構。若關閉了 interop，請以 `ROCM_BOOTSTRAP_FORCE_GFX_ARCH` 搭配 `--gpu amd` 指定。
- **Intel**：WSL2 沒有 `/sys/class/drm`，無法自動偵測，請用 `--gpu intel` 指定。
- 請解壓縮到 Linux 檔案系統（例如 `~/`），不要放在 `/mnt/c` 等 Windows 磁碟：跨系統讀取模型很慢；從原始碼執行時，與 Windows 共用同一份專案也會讓 `backend/.venv` 互相覆蓋。
- 想和 Windows 版共用模型與圖片，可把 `data` 換成指向 Windows 版 `data` 的軟連結（例如 `ln -s "/mnt/c/Better Diffusion UI/data" data`），模型只會在載入時較慢。token、設定與 log 也會一併共用，Windows 版與 WSL 版請勿同時執行。
- WSL2 預設會轉送 `127.0.0.1`，Windows 瀏覽器可直接開啟 <http://127.0.0.1:8765>；手機連線需加 `--host 0.0.0.0`，並啟用 WSL 的鏡像網路模式（`networkingMode=mirrored`）或自行設定 port 轉送。

## Triton

安裝時會一併安裝 Triton：Windows 的 NVIDIA / AMD 安裝 [`triton-windows`](https://github.com/triton-lang/triton-windows)，Intel 則使用 PyTorch XPU 內建的 `triton-xpu`；Linux / WSL2 使用 PyTorch 本身附帶的 Triton。

**需要 Triton 的功能**：

- System 分頁的 `torch.compile`
- System 分頁的 INT8 / FP8 Matmul（需先開啟 `torch.compile`）
- 使用 linear attention 的模型（例如 MOSS-Image 的 text encoder）：透過 [`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) 的 Triton kernel 加速。這與 `torch.compile` 開關無關，只要使用這類模型就會用到。

若未安裝 Triton：

- `torch.compile` 與 INT8 / FP8 Matmul 會自動停用，量化模型會比較慢（見[量化模型](#量化模型)）。
- 使用 linear attention 的模型會改用較慢的 PyTorch 實作。
- 仍可正常生成。

**系統需求**：

- **NVIDIA / AMD 共通**：
  - 需安裝 [Visual C++ 可轉散發套件](https://aka.ms/vs/17/release/vc_redist.x64.exe)（2015–2022，建議最新版）。若出現 `DLL load failed while importing libtriton`，通常是這個套件太舊。
  - `triton-windows` 正式支援 NVIDIA RTX 30 系列以上，以及 AMD RDNA2 以上。
- **NVIDIA**：
  - 不需要另外安裝 MSVC 或 CUDA Toolkit，因為 `triton-windows` 已內建 C 編譯器（TinyCC）與精簡版 CUDA 工具鏈。
  - Turing（GTX 16 / RTX 20 系列）自 Triton 3.3 起不在官方支援範圍，`torch.compile` 可能無法使用。
- **AMD**：
  - 建議安裝 [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe)，並勾選「使用 C++ 的桌面開發」（含 Windows SDK）。Triton 預設以 ROCm 內附的 `clang-cl` 編譯 launcher，它需要 MSVC 與 Windows SDK 的標頭檔；安裝位置會自動偵測，不需要從開發者命令提示字元啟動。
  - 若找不到 MSVC 或 Windows SDK，啟動時會顯示警告，並自動改用 `triton-windows` 內建的 TinyCC（Triton 官方對 ROCm 僅盡力支援）。若之後 `torch.compile` 仍失敗，再安裝上述 Build Tools 即可。
  - 若已自行設定 `CC` 環境變數，則一律使用該編譯器，不會自動切換。
- **Intel**：
  - 需安裝 [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe)，並勾選「使用 C++ 的桌面開發」。
  - 啟動時 `cl.exe` 必須在 PATH 中：請從「x64 Native Tools Command Prompt for VS」執行 `start.bat`，或先執行 `vcvars64.bat` 再啟動。否則開啟 `torch.compile` 或使用 linear attention 模型時，第一次生成就會失敗。
  - 若無法安裝 MSVC，可用 `setup.bat --no-triton`：所有模型仍可使用，只是 linear attention 模型較慢。
- **Linux / WSL2**：
  - 需要 gcc 或 clang（或以 `CC` 環境變數指定），Triton 在 Linux 沒有內建編譯器；找不到時啟動會顯示警告。

若 Triton 安裝或執行有問題，可重新安裝並加上 `--no-triton`。這會不安裝 Triton，並移除已安裝的 Triton，效果如上方「若未安裝 Triton」所述；可與 `--gpu` 一起使用：

```bat
setup.bat --no-triton
```

更換 Triton、PyTorch 版本或顯示卡驅動後，若 `torch.compile` 出錯，可刪除以下快取資料夾後重試：

- `%USERPROFILE%\.triton\cache\`
- `%TEMP%\torchinductor_<使用者名稱>\`
- Linux / WSL2：`~/.triton/cache/`、`/tmp/torchinductor_<使用者名稱>/`

## 模型與輸出資料夾（`data/`）

啟動時會自動建立以下資料夾（若想改放其他磁碟，可設定環境變數 `BETTER_DIFFUSION_UI_DATA`）：

- `data/outputs/`：生成的 PNG 圖片（依日期分資料夾存放，生成參數內嵌於圖片中）
- `data/models/`：各架構的模型元件資料夾
- `data/logs/`：執行紀錄，`latest.log` 為本次啟動、`previous.log` 為上一次啟動（回報問題時請附上）
- `data/tunableop/`：TunableOp 調校結果，依 PyTorch / BLAS 版本與 GPU 架構分檔保存，更新後不會沿用不相容的結果
- `data/.hf_cache/`：自動下載的預覽解碼器（TAESD）等 Hugging Face 快取
- `data/settings.json`：System 分頁的設定
- `data/token`：存取 token

選擇內建預設權重後按下 Generate 會自動下載缺少的 `.safetensors` 與設定檔；自行放入自訂 `.safetensors`（支援分片權重如 `*-00001-of-00004.safetensors`，介面清單只顯示第一片）後，點擊重新整理即可選用：

| 架構 | 目錄 | 元件資料夾 |
| --- | --- | --- |
| **SDXL** | `data/models/sdxl/` | `checkpoint/`（單檔 checkpoint）、`vae/`（選填）、`lora/` |
| **SDXL (Split)** | `data/models/sdxl/` | `unet/`、`text_encoder/`（CLIP-L）、`text_encoder_2/`（CLIP-G）、`vae/`、`lora/`（與 SDXL 共用目錄） |
| **Anima** | `data/models/anima/` | `transformer/`、`text_encoder/`（Qwen3-0.6B）、`vae/`（Qwen-Image VAE）、`lora/` |
| **Anima 3.8B** | `data/models/anima_3_8b/` | `transformer/`、`text_encoder_2/`（Qwen3.5-4B）、`lora/`；Qwen3-0.6B 與 VAE 沿用 Anima 的資料夾 |
| **MOSS-Image** | `data/models/moss_image/` | `transformer/`、`text_encoder/`（Qwen3.5-9B）、`vae/`（FLUX.2 VAE）、`lora/` |
| **Krea 2 Raw / Turbo** | `data/models/krea2/` | `transformer/`、`text_encoder/`（Qwen3-VL-4B）、`vae/`（Qwen-Image VAE）、`lora/`（Raw 與 Turbo 共用目錄） |

Krea 2 的 transformer 權重採 Krea 2 Community License，不提供自動下載，需自行下載後放入 `transformer/`，例如 [`Comfy-Org/Krea-2`](https://huggingface.co/Comfy-Org/Krea-2) 的 `diffusion_models/krea2_{raw,turbo}_*.safetensors`。Text encoder（原版 Qwen3-VL-4B-Instruct）與 VAE（Qwen-Image VAE）為 Apache-2.0，會自動下載；想省記憶體也可改放 `Comfy-Org/Krea-2` 的 `text_encoders/qwen3vl_4b_{fp8_scaled,int8_convrot}.safetensors`。Raw 與 Turbo 架構相同，請選擇與權重相符的架構：Raw 的 shift 依解析度自動決定，Turbo 預設 8 步、CFG 1（不使用 negative prompt）。

## LoRA

把 LoRA `.safetensors`（kohya、ComfyUI、diffusers / peft 格式；Krea 2 另支援 bias 差值 `diff_b` 與 AI-Toolkit 格式）放進架構的 `lora/` 資料夾，在 Generation 分頁的 LoRA 清單加入並調整強度即可。新增或移除 LoRA 檔案會重新載入模型。

預設每一步運算時才把 LoRA 疊加到權重上，因此只調強度不會重新載入模型，但每步會多一點時間。開啟 System 分頁的 **Fuse LoRA** 則在載入時直接把 LoRA 合併進模型權重，生成時沒有額外開銷，但改變強度會重新載入模型；適合強度已經決定、要大量生成的情況。

量化 checkpoint 也能套用 LoRA，且不會改動量化權重：LoRA 在運算時疊加到還原後的權重上；開啟 INT8 / FP8 Matmul 時則疊加在輸出上。開啟 Fuse LoRA 時量化層同樣維持這種方式，只是強度固定在載入時的值。

## 量化模型

量化過的 `.safetensors` 放進對應的元件資料夾即可選用，任何元件（diffusion model、text encoder）都適用，格式會自動辨識。量化層會以量化狀態留在記憶體中、運算時才還原成 bf16 / fp16，因此能**減少 RAM 與 VRAM 用量，但生成速度會比 bf16 / fp16 慢**（每次運算都要還原權重，ConvRot 格式最明顯）。

建議同時開啟 System 分頁的 `torch.compile`，可讓量化模型接近 bf16 的速度。還可再開啟 **INT8 / FP8 Matmul**（需先開 `torch.compile`）：輸入也量化成 INT8 / FP8 並直接以低精度矩陣運算，不再還原權重，速度可能比 bf16 更快，但圖片會與原本略有差異。FP8 格式在 NVIDIA 需 RTX 40 系列以上、AMD 需 RDNA4（Intel 依驅動而定），不支援時自動改回還原權重；帶 zero point 的 INT8 層也一樣。

| 來源 | 支援的格式 |
| --- | --- |
| **ComfyUI**（每層帶 `comfy_quant` 標記） | `float8_e4m3fn`、`float8_e5m2`、`int8_tensorwise`（含 ConvRot）、`convrot_w4a4`、`asym_w4a8_int8`、`w3a8_int8`、`w5a8_int8`、`w6a8_int8`、`mxfp8`、`nvfp4`（這兩種一律還原權重運算，不使用 INT8 / FP8 Matmul） |
| **ComfyUI 舊版** | `scaled_fp8` 檔、`_quantization_metadata` 檔頭 |
| **Unsloth**（torchao 格式，例如 [`unsloth/MOSS-Image-SFT-FP8`](https://huggingface.co/unsloth/MOSS-Image-SFT-FP8)） | FP8、INT8、INT8-ConvRot（MOSS-Image 的 SFT / Base 與 text encoder 可直接從元件選單自動下載） |

不支援：

- 其他 torchao 量化型別（例如 int4）：載入時會顯示錯誤。
- GGUF（`.gguf`）、bitsandbytes、compressed-tensors（vLLM / llm-compressor）等格式：無法使用。
- 沒有 scale 也沒有量化標記的純 FP8 檔可以載入，但會在載入時轉回 bf16 / fp16，不會節省記憶體。

## 授權

本專案以 [Apache License 2.0](LICENSE) 授權；改寫自第三方專案的程式碼與免安裝版內附元件的授權見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

自動下載或自行放入的模型權重不屬於本專案，使用時請遵守各模型的授權條款（部分模型限制商業用途）。
