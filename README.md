<img width="960" height="200" alt="AI Slop" src="https://github.com/user-attachments/assets/3df91fd6-429a-471a-ad0d-cad65281040c" />

# Better Diffusion UI [![CI](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml/badge.svg)](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml) [![GitHub Release](https://img.shields.io/github/v/release/OKTW-Network/Better-Diffusion-UI)](https://github.com/OKTW-Network/Better-Diffusion-UI/releases) [![GitHub Downloads (all assets, all releases)](https://img.shields.io/github/downloads/OKTW-Network/Better-Diffusion-UI/total)](https://github.com/OKTW-Network/Better-Diffusion-UI/releases/latest)

繁體中文 | [English](README.en.md)

在本機執行 AI 圖片生成模型，電腦與手機都能順手操作的網頁介面。

| 電腦版 | 手機版 |
| :---: | :---: |
| <img src="https://github.com/user-attachments/assets/122e1ecc-6f6b-4c63-a03e-9778f953f003" alt="Better Diffusion UI 電腦版介面截圖" width="604" /> | <img src="https://github.com/user-attachments/assets/14aa1cb1-9e27-450b-b7b6-335f7b5d1b18" alt="Better Diffusion UI 手機版介面截圖" width="157" /> |

## 特色

- **免安裝獨立環境**：首次啟動會在單一資料夾內自動建置 Python 與 PyTorch 環境，不弄亂系統。選好模型後按下 **生成** 就會自動下載並開始生成。
- **三大廠牌顯示卡皆支援**：跨 Windows、Linux 與 WSL2 支援 NVIDIA、AMD、Intel 顯示卡，自動偵測硬體並搭配對應的 PyTorch 環境。
- **多架構、模型管理與 Civitai**：支援 SDXL、Anima、Anima 3.8B、MOSS-Image、Krea 2 與 Z-Image，以及 LoRA、量化 `.safetensors` 與 `.gguf` 權重。內建 **模型管理** 與 Civitai 搜尋，可一鍵下載並自動補上封面與觸發詞。
- **兼顧效能與低記憶體**：提供多段 CPU Offload 與側欄即時 VRAM／RAM 預估，低 VRAM 顯示卡也能執行大模型，同時支援平行快速載入、`torch.compile`、低精度加速、INT8 Attention 與快取加速（附模型校準）。
- **順手的創作工作流**：支援批次生成、Profiles（儲存、快速切換與部分套用設定）、Danbooru 標籤自動補完與 A1111 權重語法（SDXL / Anima）。生成的 PNG 會內嵌完整參數，瀏覽歷史紀錄可一鍵還原。
- **電腦與手機都好用**：區網手機或平板掃描 QR Code 即可遠端操作與觀看即時預覽。介面支援繁體中文、簡體中文、日文與英文。

---

## 快速開始

### 支援的顯示卡

支援 Windows x64、Linux x86_64（含 WSL2）與 Linux arm64（僅限 NVIDIA）：

- **NVIDIA**：GTX 16 / RTX 20 系列以上，驅動程式 ≥ 580（建議 595 以上）。
- **AMD**：RX 7000 / 9000 系列與 RDNA 3 / 3.5 APU（詳細型號見 [AMD 官方清單](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)）。
- **Intel**：Arc A / B 系列獨顯與 Core Ultra 內顯，建議更新至最新驅動（見 [Intel 官方文件](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html)）。

### 下載與啟動

1. 從 [Releases](https://github.com/OKTW-Network/Better-Diffusion-UI/releases/latest) 下載對應系統的免安裝版（想使用最新開發版，可改從 [CI Artifacts](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml?query=branch%3Amain+is%3Asuccess) 下載，需登入 GitHub），解壓縮到剩餘空間充足的資料夾。
2. 啟動程式：
   - **Windows**：連點兩下 `start.bat`（僅供本機開啟，預設 `http://127.0.0.1:8765`）。想讓同一區網的手機或平板連線，改執行 `start-lan.bat` 並用手機掃描終端機上的 QR Code。
   - **Linux / WSL2**：先安裝 C 編譯器（供編譯加速使用），並參考下方「**Linux / WSL2 使用注意事項**」完成前置設定後，解壓縮並執行啟動檔：

     ```sh
     sudo apt install build-essential   # Debian / Ubuntu
     tar -xzf better-diffusion-ui-<版本>-linux-x64.tar.gz   # arm64 改用 -linux-arm64.tar.gz
     cd "Better Diffusion UI"
     ./start.sh                         # 區網連線改用 ./start-lan.sh
     ```

3. 首次啟動會自動下載執行環境與 PyTorch（約需數分鐘），完成後以瀏覽器開啟終端機顯示的網址即可開始使用。

> [!TIP]
> 網址內含登入 token，瀏覽器開啟一次後會記住狀態。若出現「登入」畫面，貼上 `data/token` 的內容即可。想改用其他 port，在終端機加上 `--port 9000` 啟動。

---

## 模型與資料

### 模型、LoRA 與量化格式

- **預設模型與 Civitai**：選單中的預設模型會自動下載。左側 **模型管理** 可瀏覽本機模型、設定封面與觸發詞（也能從 Civitai 自動補齊），切到 **Civitai** 即可搜尋或貼上模型網址一鍵下載（部分模型需先設定 Civitai API 金鑰）。
- **Krea 2**：主模型須先同意 Krea 2 授權條款才能下載，因此不會自動下載。可從 Hugging Face（[`krea/Krea-2-Raw`](https://huggingface.co/krea/Krea-2-Raw)、[`krea/Krea-2-Turbo`](https://huggingface.co/krea/Krea-2-Turbo) 或 [`Comfy-Org/Krea-2`](https://huggingface.co/Comfy-Org/Krea-2)）下載權重放入 `data/models/krea2/transformer/`，或在 **模型管理 → Civitai** 搜尋下載（仍應遵守該模型授權）。Text Encoder 與 VAE 會在首次生成時自動下載。架構請選擇對應的 Raw 或 Turbo（Turbo 預設 8 步、CFG 1、不使用負面提示詞）。
- **Z-Image**：各元件會自動下載。Turbo 官方權重是 fp32，主模型約 24.6 GB（基礎版約 12.3 GB），載入時約需 25 GB 可用 RAM。想省空間或 RAM，可自行放入 bf16 或量化版。Turbo 預設 8 步、CFG 1、不使用負面提示詞。
- **LoRA**：支援常見 kohya、ComfyUI 與 diffusers 格式，放入對應架構的 `lora/` 資料夾即可調整強度。決定強度後若要大量生成，可在 **系統** 分頁開啟 **融合 LoRA**，減少每步的額外耗時。
- **量化模型與 GGUF**：支援 ComfyUI 與 Unsloth 常見的 FP8 / INT8 / W4A8 等量化 `.safetensors`，以及擴散模型與 Text Encoder 的 `.gguf`（Q2_K–Q8_0、IQ4，SDXL 僅 UNet 支援 GGUF，請選 Split 版）。放入對應元件資料夾即可自動辨識。建議在 **系統** 分頁開啟 **加速量化模型**（W4A4、FP8 模型與 Intel 顯示卡須同時開啟 `torch.compile`，GGUF 也建議開啟 以獲得接近原版的速度）。

### 資料夾位置

所有個人檔案都存放在 `data/`（可設環境變數 `BETTER_DIFFUSION_UI_DATA` 改放其他磁碟）：`data/outputs/` 儲存生成的 PNG（依日期分資料夾，內嵌生成參數），`data/profiles/` 儲存 Profiles（`.json`）。自訂模型與 LoRA 請放入下方對應資料夾：

| 架構 | 模型資料夾 | 元件子資料夾 |
| :--- | :--- | :--- |
| **SDXL** | `data/models/sdxl/` | `checkpoint/`、`vae/`、`lora/`（Split 版以 `unet/`、`text_encoder/`、`text_encoder_2/` 取代 `checkpoint/`） |
| **Anima** | `data/models/anima/` | `transformer/`、`text_encoder/`、`vae/`、`lora/` |
| **Anima 3.8B** | `data/models/anima_3_8b/` | `transformer/`、`text_encoder_2/`、`lora/`（共用 `anima/` 的 `text_encoder/` 與 `vae/`） |
| **MOSS-Image** | `data/models/moss_image/` | `transformer/`、`text_encoder/`、`vae/`、`lora/` |
| **Krea 2 (Raw / Turbo)** | `data/models/krea2/` | `transformer/`、`text_encoder/`、`vae/`、`lora/` |
| **Z-Image** | `data/models/z_image/` | `transformer/`、`text_encoder/`、`vae/`、`lora/` |
| **Z-Image Turbo** | `data/models/z_image_turbo/` | `transformer/`（共用 `z_image/` 的 `text_encoder/`、`vae/` 與 `lora/`） |

支援分片 `.safetensors` 權重、軟連結（soft link）與 Windows 捷徑（`.lnk`，不支援網路位置），新增檔案後在介面按重新整理即可選用。

---

## 記憶體需求與 CPU Offload

以下為生成 `1024×1024` 圖片的預估值，實際用量會依解析度、系統佔用與權重精度而異（高解析度生圖請保持開啟預設的 **VAE 分塊**）。設定側欄的 GPU 名稱下方也會依目前模型、解析度與設定顯示即時預估 VRAM，滑鼠移上或點擊可查看各階段明細與 Offload 佔用的 RAM。

| 模型架構 | `Off`（全 GPU） | `Model`（預設） | `Streaming` | 建議 RAM |
| :--- | :--- | :--- | :--- | :--- |
| **SDXL** ／ **Anima** | 8–12 GB | 6–8 GB | 4–6 GB | 16 GB+ |
| **Anima 3.8B** | 20–24 GB | 12 GB | 6–8 GB | 32 GB+ |
| **MOSS-Image**（量化／原版） | 20–24 ／ 32 GB | 12–16 ／ 20–24 GB | 6–8 GB | 32+ ／ 48–64 GB |
| **Krea 2**（量化／原版） | 24+ ／ 40–48 GB | 16–20 ／ 32 GB | 6–8 GB | 32+ ／ 64 GB+ |
| **Z-Image** | 24 GB | 16 GB | 4–6 GB | 32 GB+ |

在 **系統** 分頁的 **CPU Offload** 可依硬體選擇模式：

- **`Off`（全 GPU）**：VRAM 足夠時速度最快，整個模型常駐 VRAM。
- **`Model`（預設）**：一次只將一個元件移到 GPU，速度接近 `Off` 但大幅節省 VRAM。APU／內顯因與 CPU 共用系統記憶體，只要容量足夠，建議優先使用 `Off` 或 `Model`，避免在同一份記憶體重複搬移資料。
- **`Streaming`**：非同步預取各層，讓 6–8 GB VRAM 也能執行中大型模型，建議搭配 32 GB 以上 RAM。
- **`Sequential`**：VRAM 用量最低且不會把完整模型鎖在實體記憶體，適合 4–6 GB VRAM 或用 16 GB RAM 執行大模型，但速度最慢。

> [!TIP]
> 若系統記憶體（RAM）不足導致載入模型失敗或明顯變慢，可到 **系統** 分頁關閉 **快速載入模型**，改用 mmap 讀取權重檔，讓系統在記憶體吃緊時回收頁面。

---

## 更新與移除

程式目錄分為三個資料夾：`app/`（程式本體）、`data/`（模型、圖片與設定）、`runtime/`（`uv` 管理的 Python 與套件快取，可刪除，下次啟動會自動重建）。

- **更新**：保留 `data/` 與 `runtime/`，**先刪除整個 `app/`**（請勿直接覆蓋），再放入新版 `app/` 與根目錄有變動的啟動檔。下次啟動會沿用 `runtime/` 快取並自動重建環境。
- **移除**：直接刪除整個程式資料夾即可。資料夾外可能另留有 Triton / `torch.compile` 快取（見下方常見問題）與 AMD 的 `~/.miopen`。

---

## 常見問題與疑難排解

<details>
<summary><strong>Windows 啟動時提示「未啟用長路徑」</strong></summary>

PyTorch 套件路徑可能超過 Windows 預設的 260 字元限制。請以系統管理員身分開啟命令提示字元執行以下指令並重新啟動：

```bat
reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f
```

</details>

<details>
<summary><strong>有多張顯示卡，或偵測到錯誤的顯示卡</strong></summary>

多顯卡預設偵測順序為 **NVIDIA > AMD > Intel**（一套環境僅能使用同一家廠牌）。

- **同廠牌切換**：在介面 **系統** 分頁的 **GPU** 下拉選單選擇要使用的顯示卡（預設「自動」會選記憶體最大的獨顯）。
- **改用其他廠牌／重裝環境**：在命令提示字元執行對應指令（Linux / WSL2 改用 `./setup.sh`）：

  ```bat
  setup.bat --gpu nvidia
  setup.bat --gpu amd
  setup.bat --gpu intel
  ```

  若 AMD 架構偵測錯誤或有多張 AMD 顯示卡，可先指定架構再重裝：

  ```bat
  set ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201
  setup.bat --gpu amd
  ```

- **啟動前隱藏特定顯示卡**：執行 `start.bat` 前設定環境變數即可只保留目標顯示卡（Linux / WSL2 不需加 `set`，直接寫在指令前，例如 `CUDA_VISIBLE_DEVICES=1 ./start.sh`）：
  - NVIDIA：`set CUDA_VISIBLE_DEVICES=1`（順序若與 `nvidia-smi` 不同，可加 `set CUDA_DEVICE_ORDER=PCI_BUS_ID`）
  - AMD：`set HIP_VISIBLE_DEVICES=1`
  - Intel：`set ONEAPI_DEVICE_SELECTOR=level_zero:1`

</details>

<details>
<summary><strong>開啟 torch.compile 失敗，或出現 Triton / 編譯器錯誤</strong></summary>

`torch.compile` 會用到 Triton，需要對應的系統元件：

- **NVIDIA（Windows）**：安裝最新版 [Visual C++ 可轉散發套件](https://aka.ms/vs/17/release/vc_redist.x64.exe) 即可。
- **AMD（Windows）**：除了最新版 Visual C++ 可轉散發套件，建議再安裝 [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) 並勾選「使用 C++ 的桌面開發」。未安裝時會顯示警告並改用內建的 TinyCC，但可能編譯失敗。
- **Intel（Windows）**：必須安裝 [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) 並勾選「使用 C++ 的桌面開發」。安裝後直接執行 `start.bat` 即可（會自動載入編譯環境）。若從原始碼執行，請改從「**x64 Native Tools Command Prompt for VS**」啟動。
- **Linux / WSL2**：請先安裝 `gcc` 或 `clang`（Debian / Ubuntu 可執行 `sudo apt install build-essential`）。
- **NVIDIA GTX 16 / RTX 20 系列（全平台）**：自 Triton 3.3 起不在官方支援範圍內，`torch.compile` 等加速功能可能無法正常使用或失去加速效果。

若更新驅動程式或版本後發生編譯錯誤，可刪除以下快取資料夾後重試：

- Windows：`%USERPROFILE%\.triton\cache\`、`%TEMP%\torchinductor_<使用者名稱>\`
- Linux / WSL2：`~/.triton/cache/`、`/tmp/torchinductor_<使用者名稱>/`

若環境仍無法使用 Triton，可執行 `setup.bat --no-triton`（Linux / WSL2 為 `./setup.sh --no-triton`）停用 Triton。所有模型仍可正常生成，僅會停用 `torch.compile`，以及需要它的 **加速量化模型**（W4A4、FP8 模型與 Intel 顯示卡）。

</details>

<details>
<summary><strong>Linux / WSL2 使用注意事項</strong></summary>

#### 顯示卡前置設定（Linux / WSL2）

- **NVIDIA**：無需另裝 CUDA Toolkit，但需能執行 `nvidia-smi` 供自動偵測顯示卡：
  - 一般 Linux：請確認已安裝 NVIDIA 顯示卡驅動程式（≥ 580，建議 595 以上）及 `nvidia-smi`。
  - WSL2：僅需在 Windows 安裝驅動程式（會自動提供 `/usr/lib/wsl/lib/nvidia-smi`），**不要**在 WSL2 內安裝 Linux 顯示卡驅動或含驅動的 `cuda` 套件。

- **Intel**：
  - 一般 Linux：請依 [Intel 官方文件](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html) 安裝對應的 Linux 驅動與運算套件。
  - WSL2：在 Windows 安裝最新版顯示卡驅動後，於 WSL2 內依序執行（詳見 [Intel 官方文件](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html)）：

    1. 安裝 Intel GPU 運算套件：

       ```sh
       sudo apt install -y libze1 libze-intel-gpu1 intel-opencl-icd clinfo libze-dev intel-ocloc
       ```

    2. 上述安裝會一併裝入 legacy 套件，請將其移除：

       ```sh
       sudo apt remove --purge -y intel-opencl-icd-legacy libze-intel-gpu-legacy1-1 intel-ocloc-legacy
       ```

    3. 因 WSL2 無法自動偵測 Intel 顯示卡，安裝環境時請手動指定：

       ```sh
       ./setup.sh --gpu intel
       ```

- **AMD**：Linux 請安裝支援的驅動程式。WSL2 於 Windows 安裝支援的驅動程式即可，啟動時會自動透過 Windows 驅動偵測架構（若偵測異常可參考上方「有多張顯示卡，或偵測到錯誤的顯示卡」手動指定架構）。

#### WSL2 其他注意事項

- **放在 Linux 檔案系統**：請解壓縮在 `~/` 等 Linux 路徑下，不要放在 `/mnt/c`，否則讀取模型會非常慢。
- **手機區網連線**：需於 Windows 的 `.wslconfig` 啟用鏡像網路模式（`networkingMode=mirrored`）或設定 port 轉送，再執行 `./start-lan.sh`。
- **與 Windows 版共用資料**：可在首次啟動前執行 `ln -s "/mnt/c/Better Diffusion UI/data" data` 共用模型與圖片，但兩邊請勿同時執行。

</details>

<details>
<summary><strong>從原始碼執行</strong></summary>

需先安裝 [uv](https://docs.astral.sh/uv/)、Node.js 與 [pnpm](https://pnpm.io/)：

```sh
cd frontend && pnpm install && pnpm build
cd ../backend && uv run --no-project install_torch.py
uv run better-diffusion-ui
```

</details>

> 回報問題時，請一併附上 `data/logs/latest.log`。

---

## 授權

本專案採用 [Apache License 2.0](LICENSE) 授權，第三方元件與免安裝版內附程式的授權見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

模型權重不屬於本專案，下載與使用時請遵守各模型原本的授權條款。
