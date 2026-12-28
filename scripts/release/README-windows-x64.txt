Better Diffusion UI - Windows Portable
======================================
(繁體中文說明請見下方 / Scroll down for Traditional Chinese)

Quick Start
-----------
1. Extract the folder to any path (a drive with plenty of free space is recommended).
2. Run start.bat to start the server (local access only):
   - On first run, it detects your GPU and uses the bundled app\bin\uv.exe to
     download Python 3.14, dependencies, and the matching PyTorch build
     (internet connection required; may take a few minutes).
   - Once started, open the URL printed in the terminal (includes the access token)
     in your browser. The token is stored in data\token; delete it and restart
     to generate a new one. If the Sign in screen appears, paste the contents of
     data\token (or the string after #token= in the URL).
3. To connect from a phone or PC on your LAN, run start-lan.bat and scan the
   QR code printed in the terminal.

Updating
--------
All application files live inside app\, separate from user data (data\) and the
cached environment (runtime\):
- To update, delete app\ and copy in the new app\ (and replace any updated .bat
  files in the root folder). Models and images in data\ are preserved.
- The next time you run start.bat, app\backend\.venv\ is rebuilt automatically
  from the cache and Python in runtime\.

Supported GPUs
--------------
- NVIDIA: Turing (GTX 16 / RTX 20 series) or newer, compute capability >= 7.5,
  driver >= 580 (R595+ recommended). Installs CUDA 13.2 PyTorch.
- AMD: RDNA3 (gfx1100-1103), RDNA3.5 APU (gfx1150-1153), RDNA4 (gfx1200, gfx1201).
  Installs ROCm 10.2.0 PyTorch.
- Intel: Arc A / B series discrete GPUs and Core Ultra integrated graphics
  (latest Intel graphics driver recommended). Installs XPU PyTorch.

Selecting a GPU / Reinstalling the Environment
----------------------------------------------
Auto-detection priority for multi-GPU systems is NVIDIA > AMD > Intel. To specify
a vendor manually or reinstall the environment, run from Command Prompt:
  setup.bat --gpu nvidia
  setup.bat --gpu amd
  setup.bat --gpu intel

Compiler requirements for Triton (used by torch.compile):
- NVIDIA: Visual Studio Build Tools is not required.
- AMD: Visual Studio Build Tools is recommended. Without it, a warning is shown
  and the bundled TinyCC is used, though compilation may fail.
- Intel: Visual Studio Build Tools is required. Without it, torch.compile is
  unavailable.

When installing Build Tools, select "Desktop development with C++". Once installed,
run start.bat normally (it loads the compiler environment automatically).

If Triton fails to install or run, pass --no-triton to skip it (this disables
torch.compile, as well as Faster Quantized Models for W4A4, FP8, and Intel GPUs):
  setup.bat --no-triton

If AMD architecture detection fails or you have multiple AMD GPUs, set the
environment variable before running setup.bat:
  set ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201
  setup.bat --gpu amd

Multiple GPUs
-------------
Each environment only uses GPUs from the installed vendor. To switch vendors,
reinstall with setup.bat --gpu.
When you have multiple GPUs from the same vendor, choose one under GPU in the
System tab (Auto picks the discrete GPU with the most memory).
To hide specific GPUs before launch, set the environment variable before running
start.bat (indices restart from 0 after filtering):
  set CUDA_VISIBLE_DEVICES=1              (NVIDIA; add set CUDA_DEVICE_ORDER=PCI_BUS_ID to match nvidia-smi order)
  set HIP_VISIBLE_DEVICES=1               (AMD)
  set ONEAPI_DEVICE_SELECTOR=level_zero:1 (Intel)

Windows Long Path Support
-------------------------
PyTorch package paths exceed 260 characters. Setup and startup check for Windows
long path support and warn if it is disabled, as installs or imports may fail.
Run this in an administrator Command Prompt to enable it:
  reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f

Models & Outputs (data\)
------------------------
data\models\, data\outputs\, and data\logs\ are created automatically on startup:
- data\models\sdxl\         SDXL: checkpoint\, unet\, text_encoder\, text_encoder_2\, vae\, lora\
- data\models\anima\        Anima: transformer\, text_encoder\, vae\, lora\
- data\models\anima_3_8b\   Anima 3.8B: transformer\, text_encoder_2\, lora\ (also shares text_encoder\ and vae\ from anima\)
- data\models\moss_image\   MOSS-Image: transformer\, text_encoder\, vae\, lora\
- data\models\krea2\        Krea 2 Raw / Turbo: transformer\, text_encoder\, vae\, lora\ (transformer weights must be downloaded separately)
- data\models\z_image\      Z-Image: transformer\, text_encoder\, vae\, lora\
- data\models\z_image_turbo\ Z-Image Turbo: transformer\ (also shares text_encoder\, vae\, and lora\ from z_image\)
- data\outputs\             Generated PNG images (parameters embedded in PNG metadata)
- data\logs\                Run logs (latest.log for the current run, previous.log for the previous run; attach when reporting issues)
Place .safetensors weights in each component folder; tokenizers auto-download to text_encoder\.

Folder Layout
-------------
- app\       Application files (bin\uv.exe, backend\ and its .venv\, frontend\dist\).
             Licenses: app\LICENSE (Apache-2.0) and app\THIRD_PARTY_NOTICES.md
- runtime\   Python 3.14 and package cache managed by uv (safe to delete; rebuilt on next launch)
- data\      Model weights, settings, and generated images

======================================================================

Better Diffusion UI - Windows 免安裝版
======================================

快速開始
--------
1. 將整個資料夾解壓縮到任意路徑（建議放在剩餘空間充足的磁碟）。
2. 執行 start.bat 啟動伺服器（僅本機存取）：
   - 首次執行會自動偵測顯示卡，透過內附的 app\bin\uv.exe 下載 Python 3.14、
     相依套件與對應的 PyTorch（需要網路連線，可能需時數分鐘）。
   - 啟動完成後，依終端機顯示的網址（含存取 token）以瀏覽器開啟。
     token 存放於 data\token，刪除後重新啟動即會換新。
     若頁面顯示 Sign in 畫面，貼上 data\token 的內容（或網址中 #token= 後的字串）即可登入。
3. 若要讓同一區網的手機或電腦連線，請執行 start-lan.bat，
   再用手機掃描終端機顯示的 QR Code。

更新方式
--------
所有程式內容皆放在 app\ 資料夾內，與使用者資料（data\）和快取環境（runtime\）分離：
- 更新版本時，只需刪除 app\ 資料夾並放入新版 app\（若根目錄的 .bat 檔有變動也一併替換），
  即可保留 data\ 內的模型與圖片。
- 下次執行 start.bat 時，會使用 runtime\ 內的快取與 Python 自動重新建立 app\backend\.venv\。

支援的顯示卡
------------
- NVIDIA：Turing（GTX 16 / RTX 20 系列）以上，Compute Capability >= 7.5，
  驅動程式 >= 580（建議 R595 以上），安裝 CUDA 13.2 版 PyTorch。
- AMD：RDNA3（gfx1100-1103）、RDNA3.5 APU（gfx1150-1153）、RDNA4（gfx1200、gfx1201），
  安裝 ROCm 10.2.0 版 PyTorch。
- Intel：Arc A / B 系列獨立顯卡與 Core Ultra 內顯（建議安裝最新 Intel 顯示卡驅動程式），
  安裝 XPU 版 PyTorch。

手動指定顯示卡 / 重新安裝環境
----------------------------
多顯卡預設優先順序為 NVIDIA > AMD > Intel。若要手動指定或重新安裝環境，
可在命令提示字元執行：
  setup.bat --gpu nvidia
  setup.bat --gpu amd
  setup.bat --gpu intel

Triton（torch.compile 會用到）的編譯器需求：
- NVIDIA：不需安裝 Visual Studio Build Tools。
- AMD：建議安裝 Visual Studio Build Tools。未安裝時會顯示警告並改用內建的 TinyCC，
  但可能編譯失敗。
- Intel：必須安裝 Visual Studio Build Tools，否則無法使用 torch.compile。

安裝 Build Tools 時請勾選「使用 C++ 的桌面開發」。
安裝後直接執行 start.bat 即可（會自動載入編譯環境）。

若 Triton 安裝或執行有問題，可加上 --no-triton 略過（這會停用 torch.compile，
以及 W4A4、FP8 模型與 Intel 顯示卡的「加速量化模型」）：
  setup.bat --no-triton

若 AMD 架構偵測錯誤或有多張 AMD 顯示卡，可先設定環境變數再執行 setup.bat：
  set ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201
  setup.bat --gpu amd

多張顯示卡
----------
只能使用已安裝那一家廠商的顯示卡。換廠商請用 setup.bat --gpu 重新安裝。
同一廠商有多張卡時，可在「系統」分頁的 GPU 選擇使用哪一張（自動選記憶體最大的獨立顯卡）。
若要在啟動前隱藏某些卡，可先設定環境變數再執行 start.bat（設定後編號從 0 重新開始）：
  set CUDA_VISIBLE_DEVICES=1              （NVIDIA，加 set CUDA_DEVICE_ORDER=PCI_BUS_ID 可改用 nvidia-smi 的順序）
  set HIP_VISIBLE_DEVICES=1               （AMD）
  set ONEAPI_DEVICE_SELECTOR=level_zero:1 （Intel）

Windows 長路徑支援
------------------
PyTorch 相關套件的路徑超過 260 字元，安裝與每次啟動時會檢查 Windows 長路徑支援，
未啟用時會顯示警告，可能導致安裝或載入失敗。請以系統管理員身分開啟命令提示字元執行：
  reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f

模型與輸出資料夾（data\）
-------------------------
啟動時會自動建立 data\models\、data\outputs\ 與 data\logs\：
- data\models\sdxl\         SDXL：checkpoint\、unet\、text_encoder\、text_encoder_2\、vae\、lora\
- data\models\anima\        Anima：transformer\、text_encoder\、vae\、lora\
- data\models\anima_3_8b\   Anima 3.8B：transformer\、text_encoder_2\、lora\（另沿用 anima\ 的 text_encoder\ 與 vae\）
- data\models\moss_image\   MOSS-Image：transformer\、text_encoder\、vae\、lora\
- data\models\krea2\        Krea 2 Raw / Turbo：transformer\、text_encoder\、vae\、lora\（transformer 權重需自行下載）
- data\models\z_image\      Z-Image：transformer\、text_encoder\、vae\、lora\
- data\models\z_image_turbo\ Z-Image Turbo：transformer\（另沿用 z_image\ 的 text_encoder\、vae\ 與 lora\）
- data\outputs\              生成的 PNG 圖片（參數內嵌於 PNG metadata）
- data\logs\                 執行紀錄（latest.log 為本次、previous.log 為上一次啟動，回報問題時請附上）
各元件資料夾放 .safetensors 權重，tokenizer 會自動下載到 text_encoder\

資料夾結構
----------
- app\       程式本體（包含 bin\uv.exe、backend\ 與虛擬環境 .venv\、前端網頁 frontend\dist\），
             授權條款見 app\LICENSE（Apache-2.0）與 app\THIRD_PARTY_NOTICES.md
- runtime\   由 uv 管理的 Python 3.14 與套件快取（可刪除，下次啟動會自動重建）
- data\      模型權重、設定與生成的圖片
