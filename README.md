<img width="960" height="200" alt="AI Slop" src="https://github.com/user-attachments/assets/3df91fd6-429a-471a-ad0d-cad65281040c" />

# Better Diffusion UI [![CI](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml/badge.svg)](https://github.com/OKTW-Network/Better-Diffusion-UI/actions/workflows/ci.yml) [![GitHub Release](https://img.shields.io/github/v/release/OKTW-Network/Better-Diffusion-UI)](https://github.com/OKTW-Network/Better-Diffusion-UI/releases) [![GitHub Downloads (all assets, all releases)](https://img.shields.io/github/downloads/OKTW-Network/Better-Diffusion-UI/total)](https://github.com/OKTW-Network/Better-Diffusion-UI/releases/latest)

繁體中文 | [English](README.en.md)

在本機執行 AI 圖片生成模型，電腦與手機都能順手操作的網頁介面。

| 電腦版 | 手機版 |
| :---: | :---: |
| <img src="https://github.com/user-attachments/assets/122e1ecc-6f6b-4c63-a03e-9778f953f003" alt="Better Diffusion UI 電腦版介面截圖" width="604" /> | <img src="https://github.com/user-attachments/assets/14aa1cb1-9e27-450b-b7b6-335f7b5d1b18" alt="Better Diffusion UI 手機版介面截圖" width="157" /> |

## 特色

- **獨立環境，不弄亂系統**：首次啟動會自動建置執行環境，所有檔案都集中在同一個資料夾。選好模型後按下 **生成** 就會自動下載並開始生成。
- **支援三大廠牌顯示卡**：NVIDIA、AMD、Intel 顯示卡皆可使用，自動偵測硬體並搭配對應的 PyTorch 環境。
- **效能與記憶體兼顧**：支援平行快速載入模型、`torch.compile` 與低精度加速，同時提供 CPU Offload 與量化模型支援，高階顯示卡跑得更快，VRAM 較小也能順利生成。還可以開啟 **Cache**，沿用相鄰步驟的計算結果，以些微的畫面差異換取更快的生成速度（建議搭配 Euler、DPM++ 2M 等 ODE Sampler）。
- **多架構與 LoRA 支援**：支援 SDXL、Anima、Anima 3.8B、MOSS-Image 與 Krea 2，也能直接放入自己的模型與 LoRA。
- **電腦與手機都順手**：支援區網手機掃描 QR Code 遠端操作與即時生成預覽。介面支援繁中、簡中、日文與英文，提示詞支援 Danbooru 標籤自動補完（SDXL 與 Anima 系列亦支援 A1111 權重語法）。生成的 PNG 會內嵌完整參數，瀏覽歷史圖庫時可一鍵還原參數。

---

## 快速開始

### 支援的顯示卡

| 廠牌 | 支援範圍（Windows x64 / Linux x86_64，Linux arm64 僅支援 NVIDIA） | 需求與參考 |
| :--- | :--- | :--- |
| **NVIDIA** | GTX 16 / RTX 20 系列以上 | 驅動程式 ≥ 580（建議 595 以上） |
| **AMD** | RX 7000 / 9000 系列與 RDNA 3 / 3.5 APU | 詳細型號見 [AMD 官方清單](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html) |
| **Intel** | Arc A / B 系列獨顯與 Core Ultra 內顯 | 建議更新至最新驅動，見 [Intel 官方文件](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html) |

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

### 更新與移除

程式目錄分為三個資料夾：`app/`（程式本體）、`data/`（模型、圖片與設定）、`runtime/`（`uv` 管理的 Python 與套件快取，可刪除，下次啟動會自動重建）。

- **更新**：保留 `data/` 與 `runtime/`，**先刪除整個 `app/`**（請勿直接覆蓋），再放入新版 `app/` 與根目錄有變動的啟動檔。下次啟動會沿用 `runtime/` 快取並自動重建環境。
- **移除**：直接刪除整個程式資料夾即可。資料夾外可能另留有 Triton / `torch.compile` 快取（見下方常見問題）與 AMD 的 `~/.miopen`。

---

## 硬體需求與 CPU Offload 建議

### 各模型預估記憶體需求

以生成 `1024×1024` 圖片為基準的預估值，實際用量會依解析度、系統佔用與是否使用量化模型而有差異（高解析度生圖請保持開啟預設的 **VAE 分塊**）。設定側欄的 GPU 名稱下方也會依目前的模型、解析度與設定顯示預估 VRAM，將游標移到長條上或點擊可看各階段的明細，以及 CPU Offload 會佔用的 RAM。

| 模型架構 | 模型大小（約） | 建議 VRAM（`Off` ／ `Model` ／ `Streaming`） | 建議系統記憶體（RAM） |
| :--- | :--- | :--- | :--- |
| **SDXL** | 約 6.5 GB | 10–12 GB ／ 6–8 GB ／ 4–6 GB | 16 GB+ |
| **Anima** | 原版（2B）約 5.2 GB<br>2.9B 約 6.8 GB | 原版：8 GB ／ 6 GB ／ 4–6 GB<br>2.9B：10–12 GB ／ 8 GB ／ 4–6 GB | 16 GB+ |
| **Anima 3.8B** | 約 14–17 GB | 20–24 GB ／ 12 GB ／ 6–8 GB | 32 GB+ |
| **MOSS-Image** | 原版約 25 GB<br>量化約 16 GB | 原版：32 GB ／ 20–24 GB ／ 6–8 GB<br>量化：20–24 GB ／ 12–16 GB ／ 6–8 GB | 原版：48–64 GB<br>量化：32 GB+ |
| **Krea 2（Raw / Turbo）** | 原版約 32 GB<br>FP8／INT8 約 17–20 GB | 原版：40–48 GB ／ 32 GB ／ 8 GB<br>量化：24 GB+ ／ 16–20 GB ／ 6–8 GB | 原版：64 GB+<br>量化：32 GB+ |

### 各等級硬體建議的 CPU Offload 模式

可在網頁的 **系統** 分頁調整 **CPU Offload**，在速度與記憶體用量之間取捨：

| 硬體等級 | 建議模式 | 說明 |
| :--- | :--- | :--- |
| **高階**<br>（24–32 GB+ VRAM） | **`Off`**（Full GPU）<br>超大原版模型用 **`Model`** | 模型全放 VRAM，速度最快。執行 MOSS-Image 或 Krea 2 原版 BF16 時，若 VRAM 不足改用 `Model`，速度幾乎沒有影響。 |
| **中高階**<br>（12–16 GB VRAM、32 GB+ RAM） | 輕量模型用 **`Off`**<br>中大型模型用 **`Model`**<br>超大模型用 **`Streaming`** | SDXL 與 Anima 可直接全放 VRAM，Anima 3.8B 與量化版 MOSS-Image／Krea 2 適合用 `Model`（一次只載入單一元件），原版大模型改用 `Streaming`。 |
| **主流**<br>（8 GB VRAM、16–32 GB RAM） | 輕量模型用 **`Model`**<br>中大型模型用 **`Streaming`** | SDXL 與 Anima 用 `Model` 速度接近全放 VRAM，中大型模型則改用 `Streaming` 非同步預取各層。使用 `Streaming` 建議配 32 GB 以上 RAM，若僅 16 GB 請搭配量化模型或改用 `Sequential`。 |
| **入門／記憶體吃緊**<br>（4–6 GB VRAM，或 16 GB RAM 跑大模型） | **`Streaming`**（RAM 充足）<br>**`Sequential`**（RAM 不足） | `Sequential` 所需 VRAM 最低，也不會把整個模型鎖定在實體記憶體，適合 VRAM 與系統記憶體都吃緊的環境，但速度最慢。 |
| **APU／內顯**<br>（如 AMD RDNA 3 / 3.5 APU、Intel Core Ultra） | 優先 **`Off`** 或 **`Model`** | 內顯與 CPU 共用系統記憶體，只要可用 VRAM 足夠，優先選擇 `Off` 或 `Model`，避免在同一份記憶體間重複搬移資料。 |

> [!TIP]
> 系統記憶體（RAM）不足導致載入模型失敗或明顯變慢時，可到 **系統** 分頁關閉 **快速載入模型**，改用 mmap 讀取模型檔，讓系統在記憶體吃緊時可以回收權重頁面。

---

## 圖片、模型與 LoRA 放在哪裡？

所有個人檔案都存放在 `data/` 資料夾（想改放其他磁碟，可設定環境變數 `BETTER_DIFFUSION_UI_DATA`）：

- **生成的圖片**：儲存在 `data/outputs/`（依日期分資料夾），生成參數會直接寫進 PNG 中。
- **Profiles 設定檔**：儲存在 `data/profiles/`（每筆一個 `.json` 檔），可在左側 **Profiles** 面板快速切換、部分儲存／載入與直接編輯設定。
- **自訂模型與 LoRA**：選單中的預設模型會自動下載。要使用自己的 `.safetensors` 模型（也支援分片權重），放入下方對應的資料夾後，在介面按下重新整理即可選用：

| 架構 | 模型資料夾 | 元件子資料夾 |
| :--- | :--- | :--- |
| **SDXL** | `data/models/sdxl/` | `checkpoint/`、`vae/`、`lora/`（Split 版以 `unet/`、`text_encoder/`、`text_encoder_2/` 取代 `checkpoint/`） |
| **Anima** | `data/models/anima/` | `transformer/`、`text_encoder/`、`vae/`、`lora/` |
| **Anima 3.8B** | `data/models/anima_3_8b/` | `transformer/`、`text_encoder_2/`、`lora/`（共用 `anima/` 的 `text_encoder/` 與 `vae/`） |
| **MOSS-Image** | `data/models/moss_image/` | `transformer/`、`text_encoder/`、`vae/`、`lora/` |
| **Krea 2 (Raw / Turbo)** | `data/models/krea2/` | `transformer/`、`text_encoder/`、`vae/`、`lora/` |

- **把模型放在其他位置**：支援軟連結（soft link）與捷徑（`.lnk`，僅限 Windows，不支援網路位置），放入對應的元件子資料夾即可。
- **Krea 2**：主模型（Diffusion Model）須先同意 Krea 2 授權條款才能下載，因此不會自動下載，請用以下任一方式取得：
  - 從 Hugging Face（[`krea/Krea-2-Raw`](https://huggingface.co/krea/Krea-2-Raw)、[`krea/Krea-2-Turbo`](https://huggingface.co/krea/Krea-2-Turbo) 或 [`Comfy-Org/Krea-2`](https://huggingface.co/Comfy-Org/Krea-2)）下載權重，放入 `data/models/krea2/transformer/`。
  - 在「模型管理 → Civitai」搜尋 Krea 2 模型後按下載，按下即表示同意該模型的授權。

  Text Encoder 與 VAE 會在第一次生成時自動下載。架構請選擇與權重對應的 Raw 或 Turbo（Turbo 預設 8 步、CFG 1、不使用負面提示詞）。
- **模型管理與 Civitai**：左側的「模型管理」可以瀏覽本機模型、設定封面與觸發詞，也能自動從 Civitai 補上觸發詞與封面。按 **Civitai** 就能搜尋（或直接貼上模型網址）並一鍵下載，部分模型需要先在 Civitai 帳號設定建立 API 金鑰並貼上。
- **LoRA**：支援常見 kohya、ComfyUI、diffusers 格式，放入架構的 `lora/` 資料夾即可在生成頁面調整強度。決定強度後若要大量生成，可在 **系統** 分頁開啟 **融合 LoRA** 減少每步的額外耗時。
- **量化模型（省記憶體）**：支援 ComfyUI 與 Unsloth 常見的 FP8 / INT8 / W4A8 等 `.safetensors` 權重，放入對應元件資料夾即可自動辨識。建議開啟 **系統** 分頁的 **加速量化模型**（W4A4、FP8 模型與 Intel 顯示卡須同時開啟 `torch.compile`），獲得接近甚至超越原版的速度。
- **GGUF**：擴散模型與 Text Encoder 可使用 `.gguf`（Q2_K 到 Q8_0、IQ4），放入對應元件資料夾即可，適合 VRAM 較少的顯示卡。SDXL 只支援 UNet 的 GGUF，請選擇 Split 版。建議開啟 `torch.compile`，速度可接近原版。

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

- **NVIDIA / AMD（Windows）**：請安裝最新版 [Visual C++ 可轉散發套件](https://aka.ms/vs/17/release/vc_redist.x64.exe)。NVIDIA 不需另裝 MSVC。AMD 找不到 MSVC 時會發出警告並改用內建的 TinyCC，若遇編譯失敗，建議安裝 [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) 並勾選「使用 C++ 的桌面開發」。
- **Intel（Windows）**：需安裝 [Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe)（勾選「使用 C++ 的桌面開發」），並從「**x64 Native Tools Command Prompt for VS**」執行 `start.bat`。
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
