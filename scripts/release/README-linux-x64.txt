Better Diffusion UI - Linux x86_64 / WSL2 Portable
==================================================
(繁體中文說明請見下方 / Scroll down for Traditional Chinese)

Quick Start
-----------
1. Extract to any path (a drive with plenty of free space is recommended. On WSL2,
   extract to the Linux filesystem such as ~/, not /mnt/c, or model loading will
   be very slow):
     tar -xzf better-diffusion-ui-<version>-linux-x64.tar.gz
     cd "Better Diffusion UI"
   To share models and images with the Windows build on WSL2, create a symlink to
   the Windows data folder before first launch (loading will be slower, and token,
   settings, and logs are shared; do not run both at the same time):
     ln -s "/mnt/c/Better Diffusion UI/data" data
2. Run ./start.sh to start the server (local access only):
   - On first run, it detects your GPU and uses the bundled app/bin/uv to download
     Python 3.14, dependencies, and the matching PyTorch build (internet connection
     required; may take a few minutes).
   - Once started, open the URL printed in the terminal (includes the access token)
     in your browser. The token is stored in data/token; delete it and restart
     to generate a new one. If the Sign in screen appears, paste the contents of
     data/token (or the string after #token= in the URL).
3. To connect from a phone or PC on your LAN, run ./start-lan.sh and scan the QR
   code printed in the terminal. On WSL2, enable mirrored networking
   (networkingMode=mirrored in .wslconfig) or configure port forwarding first.

Updating
--------
All application files live inside app/, separate from user data (data/) and the
cached environment (runtime/):
- To update, delete app/ and copy in the new app/ (and replace any updated .sh
  files in the root folder). Models and images in data/ are preserved.
- The next time you run ./start.sh, app/backend/.venv/ is rebuilt automatically
  from the cache and Python in runtime/.

Supported GPUs
--------------
- NVIDIA: Turing (GTX 16 / RTX 20 series) or newer, compute capability >= 7.5,
  driver >= 580 (R595+ recommended). Installs CUDA 13.2 PyTorch.
  See "Linux / WSL2 GPU Prerequisites" below.
- AMD: RDNA3 (gfx1100-1103), RDNA3.5 APU (gfx1150-1153), RDNA4 (gfx1200, gfx1201).
  Installs ROCm 10.2.0 PyTorch. On WSL2, architecture is detected via the Windows
  driver's clinfo.exe.
- Intel: Arc A / B series discrete GPUs and Core Ultra integrated graphics.
  Installs XPU PyTorch. See "Linux / WSL2 GPU Prerequisites" below (WSL2 cannot
  auto-detect Intel GPUs; run ./setup.sh --gpu intel).

Linux / WSL2 GPU Prerequisites
------------------------------
- NVIDIA (no CUDA Toolkit needed, but nvidia-smi must work for auto-detection):
  * Native Linux: Make sure the NVIDIA driver (>= 580, R595+ recommended) and
    nvidia-smi are installed.
  * WSL2: Install only the Windows driver (which provides /usr/lib/wsl/lib/nvidia-smi).
    Do not install a Linux display driver or a cuda package containing a driver in WSL2.

- Intel (see https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html):
  * Native Linux: Install the Linux driver and compute packages following the official docs above.
  * WSL2: After installing the latest graphics driver on Windows, run inside WSL2:
    1. Install Intel GPU compute packages:
         sudo apt install -y libze1 libze-intel-gpu1 intel-opencl-icd clinfo libze-dev intel-ocloc
    2. Remove the legacy packages pulled in by the step above:
         sudo apt remove --purge -y intel-opencl-icd-legacy libze-intel-gpu-legacy1-1 intel-ocloc-legacy
    3. Specify Intel manually, since WSL2 cannot auto-detect Intel GPUs:
         ./setup.sh --gpu intel

Selecting a GPU / Reinstalling the Environment
----------------------------------------------
Auto-detection priority for multi-GPU systems is NVIDIA > AMD > Intel. To specify
a vendor manually or reinstall the environment:
  ./setup.sh --gpu nvidia
  ./setup.sh --gpu amd
  ./setup.sh --gpu intel

If AMD architecture detection fails or you have multiple AMD GPUs, specify the
architecture first:
  ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201 ./setup.sh --gpu amd

Multiple GPUs
-------------
Each environment only uses GPUs from the installed vendor. To switch vendors,
reinstall with ./setup.sh --gpu.
When you have multiple GPUs from the same vendor, choose one under GPU in the
System tab (Auto picks the discrete GPU with the most memory).
To hide specific GPUs before launch, set the environment variable before the
command (indices restart from 0 after filtering):
  CUDA_VISIBLE_DEVICES=1 ./start.sh               (NVIDIA; add CUDA_DEVICE_ORDER=PCI_BUS_ID to match nvidia-smi order)
  HIP_VISIBLE_DEVICES=1 ./start.sh                (AMD)
  ONEAPI_DEVICE_SELECTOR=level_zero:1 ./start.sh  (Intel)

Triton
------
torch.compile uses Triton, which needs a C compiler (gcc or clang); a warning is
shown on startup if none is found. On Debian / Ubuntu:
  sudo apt install build-essential
To skip Triton (this disables torch.compile, as well as Faster Quantized Models
for W4A4, FP8, and Intel GPUs):
  ./setup.sh --no-triton

Models & Outputs (data/)
------------------------
data/models/, data/outputs/, and data/logs/ are created automatically on startup:
- data/models/sdxl/         SDXL: checkpoint/, unet/, text_encoder/, text_encoder_2/, vae/, lora/
- data/models/anima/        Anima: transformer/, text_encoder/, vae/, lora/
- data/models/anima_3_8b/   Anima 3.8B: transformer/, text_encoder_2/, lora/ (also shares text_encoder/ and vae/ from anima/)
- data/models/moss_image/   MOSS-Image: transformer/, text_encoder/, vae/, lora/
- data/models/krea2/        Krea 2 Raw / Turbo: transformer/, text_encoder/, vae/, lora/ (transformer weights must be downloaded separately)
- data/models/z_image/      Z-Image: transformer/, text_encoder/, vae/, lora/
- data/models/z_image_turbo/ Z-Image Turbo: transformer/ (also shares text_encoder/, vae/, and lora/ from z_image/)
- data/outputs/             Generated PNG images (parameters embedded in PNG metadata)
- data/logs/                Run logs (latest.log for the current run, previous.log for the previous run; attach when reporting issues)
Place .safetensors weights in each component folder; tokenizers auto-download to text_encoder/.

Folder Layout
-------------
- app/       Application files (bin/uv, backend/ and its .venv/, frontend/dist/).
             Licenses: app/LICENSE (Apache-2.0) and app/THIRD_PARTY_NOTICES.md
- runtime/   Python 3.14 and package cache managed by uv (safe to delete; rebuilt on next launch)
- data/      Model weights, settings, and generated images

======================================================================

Better Diffusion UI - Linux x86_64 / WSL2 免安裝版
==================================================

快速開始
--------
1. 解壓縮到任意路徑（建議放在剩餘空間充足的磁碟，WSL2 請放在 Linux 檔案系統，例如 ~/，
   不要放在 /mnt/c 等 Windows 磁碟，否則讀取模型很慢）：
     tar -xzf better-diffusion-ui-<版本>-linux-x64.tar.gz
     cd "Better Diffusion UI"
   WSL2 想和 Windows 版共用模型與圖片，可在首次啟動前建立指向 Windows 版 data 的軟連結
   （模型載入會較慢，token、設定與 log 也會共用，兩邊請勿同時執行）：
     ln -s "/mnt/c/Better Diffusion UI/data" data
2. 執行 ./start.sh 啟動伺服器（僅本機存取）：
   - 首次執行會自動偵測顯示卡，透過內附的 app/bin/uv 下載 Python 3.14、
     相依套件與對應的 PyTorch（需要網路連線，可能需時數分鐘）。
   - 啟動完成後，依終端機顯示的網址（含存取 token）以瀏覽器開啟。
     token 存放於 data/token，刪除後重新啟動即會換新。
     若頁面顯示 Sign in 畫面，貼上 data/token 的內容（或網址中 #token= 後的字串）即可登入。
3. 若要讓同一區網的手機或電腦連線，請執行 ./start-lan.sh，
   再用手機掃描終端機顯示的 QR Code。WSL2 需另外啟用鏡像網路模式
   （.wslconfig 的 networkingMode=mirrored）或自行設定 port 轉送。

更新方式
--------
所有程式內容皆放在 app/ 資料夾內，與使用者資料（data/）和快取環境（runtime/）分離：
- 更新版本時，只需刪除 app/ 並放入新版 app/（若根目錄的 .sh 檔有變動也一併替換），
  即可保留 data/ 內的模型與圖片。
- 下次執行 ./start.sh 時，會使用 runtime/ 內的快取與 Python 自動重新建立 app/backend/.venv/。

支援的顯示卡
------------
- NVIDIA：Turing（GTX 16 / RTX 20 系列）以上，Compute Capability >= 7.5，
  驅動程式 >= 580（建議 R595 以上），安裝 CUDA 13.2 版 PyTorch。
  前置套件請見下方「Linux / WSL2 顯示卡前置設定」。
- AMD：RDNA3（gfx1100-1103）、RDNA3.5 APU（gfx1150-1153）、RDNA4（gfx1200、gfx1201），
  安裝 ROCm 10.2.0 版 PyTorch。WSL2 會透過 Windows 驅動附帶的 clinfo.exe 偵測架構。
- Intel：Arc A / B 系列獨立顯卡與 Core Ultra 內顯，安裝 XPU 版 PyTorch。
  前置套件請見下方「Linux / WSL2 顯示卡前置設定」（WSL2 無法自動偵測，請執行 ./setup.sh --gpu intel）。

Linux / WSL2 顯示卡前置設定
---------------------------
- NVIDIA（無需另裝 CUDA Toolkit，但需能執行 nvidia-smi 供自動偵測顯示卡）：
  * 一般 Linux：請確認已安裝 NVIDIA 顯示卡驅動程式（>= 580，建議 R595 以上）及 nvidia-smi。
  * WSL2：僅需在 Windows 安裝驅動（會自動提供 /usr/lib/wsl/lib/nvidia-smi），不要在 WSL2 內安裝 Linux 驅動或含驅動的 cuda 套件。

- Intel（參考 https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-16.html）：
  * 一般 Linux：請依上方官方文件安裝對應的 Linux 驅動與運算套件。
  * WSL2：在 Windows 安裝最新版顯示卡驅動後，於 WSL2 內依序執行：
    1. 安裝 Intel GPU 運算套件：
         sudo apt install -y libze1 libze-intel-gpu1 intel-opencl-icd clinfo libze-dev intel-ocloc
    2. 上述安裝會一併裝入 legacy 套件，請將其移除：
         sudo apt remove --purge -y intel-opencl-icd-legacy libze-intel-gpu-legacy1-1 intel-ocloc-legacy
    3. 因 WSL2 無法自動偵測 Intel 顯示卡，手動指定 Intel 環境：
         ./setup.sh --gpu intel

手動指定顯示卡 / 重新安裝環境
----------------------------
多顯卡預設優先順序為 NVIDIA > AMD > Intel。若要手動指定或重新安裝環境：
  ./setup.sh --gpu nvidia
  ./setup.sh --gpu amd
  ./setup.sh --gpu intel

若 AMD 架構偵測錯誤或有多張 AMD 顯示卡，可先指定架構：
  ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201 ./setup.sh --gpu amd

多張顯示卡
----------
只能使用已安裝那一家廠商的顯示卡。換廠商請用 ./setup.sh --gpu 重新安裝。
同一廠商有多張卡時，可在「系統」分頁的 GPU 選擇使用哪一張（自動選記憶體最大的獨立顯卡）。
若要在啟動前隱藏某些卡，可在指令前設定環境變數（設定後編號從 0 重新開始）：
  CUDA_VISIBLE_DEVICES=1 ./start.sh               （NVIDIA，加 CUDA_DEVICE_ORDER=PCI_BUS_ID 可改用 nvidia-smi 的順序）
  HIP_VISIBLE_DEVICES=1 ./start.sh                （AMD）
  ONEAPI_DEVICE_SELECTOR=level_zero:1 ./start.sh  （Intel）

Triton
------
torch.compile 會用到 Triton，它需要 C 編譯器（gcc 或 clang），找不到時啟動會顯示警告。
Debian / Ubuntu 可執行：
  sudo apt install build-essential
若不想安裝編譯器，可加上 --no-triton 略過 Triton（這會停用 torch.compile，
以及 W4A4、FP8 模型與 Intel 顯示卡的「加速量化模型」）：
  ./setup.sh --no-triton

模型與輸出資料夾（data/）
-------------------------
啟動時會自動建立 data/models/、data/outputs/ 與 data/logs/：
- data/models/sdxl/         SDXL：checkpoint/、unet/、text_encoder/、text_encoder_2/、vae/、lora/
- data/models/anima/        Anima：transformer/、text_encoder/、vae/、lora/
- data/models/anima_3_8b/   Anima 3.8B：transformer/、text_encoder_2/、lora/（另沿用 anima/ 的 text_encoder/ 與 vae/）
- data/models/moss_image/   MOSS-Image：transformer/、text_encoder/、vae/、lora/
- data/models/krea2/        Krea 2 Raw / Turbo：transformer/、text_encoder/、vae/、lora/（transformer 權重需自行下載）
- data/models/z_image/      Z-Image：transformer/、text_encoder/、vae/、lora/
- data/models/z_image_turbo/ Z-Image Turbo：transformer/（另沿用 z_image/ 的 text_encoder/、vae/ 與 lora/）
- data/outputs/             生成的 PNG 圖片（參數內嵌於 PNG metadata）
- data/logs/                執行紀錄（latest.log 為本次、previous.log 為上一次啟動，回報問題時請附上）
各元件資料夾放 .safetensors 權重，tokenizer 會自動下載到 text_encoder/

資料夾結構
----------
- app/       程式本體（包含 bin/uv、backend/ 與虛擬環境 .venv/、前端網頁 frontend/dist/），
             授權條款見 app/LICENSE（Apache-2.0）與 app/THIRD_PARTY_NOTICES.md
- runtime/   由 uv 管理的 Python 3.14 與套件快取（可刪除，下次啟動會自動重建）
- data/      模型權重、設定與生成的圖片
