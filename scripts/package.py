"""Build a Windows x64 portable release package for Better Diffusion UI.

Usage:
    uv run --no-project scripts/package.py
"""

import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_FILES = (".python-version", "pyproject.toml", "uv.lock", "install_torch.py")
LAUNCHER_FILES = ("setup.bat", "start.bat", "start-lan.bat")
LICENSE_FILES = ("LICENSE", "THIRD_PARTY_NOTICES.md")
GEIST_LICENSE = Path("frontend/node_modules/@fontsource-variable/geist/LICENSE")

README_TXT = """\
Better Diffusion UI - Windows 免安裝版
======================================

快速開始
--------
1. 將整個資料夾解壓縮到任意路徑（建議放在剩餘空間充足的磁碟）。
2. 執行 start.bat 啟動伺服器（僅本機存取）：
   - 首次執行會自動偵測顯示卡，透過內附的 app\\bin\\uv.exe 下載 Python 3.14、
     相依套件與對應的 PyTorch（需要網路連線，可能需時數分鐘）。
   - 啟動完成後，依終端機顯示的網址（含存取 token）以瀏覽器開啟。
     token 存放於 data\\token，刪除後重新啟動即會換新。
3. 若要讓同一區網的手機或電腦連線，請執行 start-lan.bat，
   再用手機掃描終端機顯示的 QR Code。

更新方式
--------
所有程式內容皆放在 app\\ 資料夾內，與使用者資料（data\\）和快取環境（runtime\\）分離：
- 更新版本時，只需刪除 app\\ 資料夾並放入新版 app\\（若根目錄的 .bat 檔有變動也一併替換），
  即可保留 data\\ 內的模型與圖片。
- 下次執行 start.bat 時，會使用 runtime\\ 內的快取與 Python 自動重新建立 app\\backend\\.venv\\。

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

Triton（torch.compile 與使用 linear attention 的模型會用到）的編譯器需求：
- NVIDIA：不需要另外安裝 MSVC。
- AMD：建議安裝 Visual Studio Build Tools 並勾選「使用 C++ 的桌面開發」；
  找不到時會顯示警告並自動改用內建的 TinyCC。
- Intel：需安裝 Visual Studio Build Tools 並勾選「使用 C++ 的桌面開發」，
  並從「x64 Native Tools Command Prompt for VS」執行 start.bat，
  否則開啟 torch.compile 或使用 linear attention 模型時會生成失敗。

若 Triton 安裝或執行有問題，可加上 --no-triton 不安裝 Triton（會停用 torch.compile，linear attention 模型也會變慢）：
  setup.bat --no-triton

若 AMD 架構偵測錯誤或有多張 AMD 顯示卡，可先設定環境變數再執行 setup.bat：
  set ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201
  setup.bat --gpu amd

Windows 長路徑支援
------------------
PyTorch 相關套件的路徑超過 260 字元，安裝與每次啟動時會檢查 Windows 長路徑支援，
未啟用時會顯示警告，可能導致安裝或載入失敗。請以系統管理員身分開啟命令提示字元執行：
  reg add HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f

模型與輸出資料夾（data\\）
-------------------------
啟動時會自動建立 data\\models\\ 與 data\\outputs\\：
- data\\models\\sdxl\\         SDXL：checkpoint\\、unet\\、text_encoder\\、text_encoder_2\\、vae\\
- data\\models\\anima\\        Anima：transformer\\、text_encoder\\、vae\\
- data\\models\\moss_image\\   MOSS-Image：transformer\\、text_encoder\\、vae\\
- data\\outputs\\              生成的 PNG 圖片（參數內嵌於 PNG metadata）
各元件資料夾放 .safetensors 權重，tokenizer 會自動下載到 text_encoder\\

資料夾結構
----------
- app\\       程式本體（包含 bin\\uv.exe、backend\\ 與虛擬環境 .venv\\、前端網頁 frontend\\dist\\），
             授權條款見 app\\LICENSE（Apache-2.0）與 app\\THIRD_PARTY_NOTICES.md
- runtime\\   由 uv 管理的 Python 3.14 與套件快取
- data\\      模型權重、設定與生成的圖片
"""


def read_version(pyproject_path: Path) -> str:
    """Read [project].version from pyproject.toml."""
    with pyproject_path.open("rb") as f:
        data = tomllib.load(f)
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"Missing [project].version in {pyproject_path}")
    return version.strip()


def find_uv_exe() -> Path:
    """Locate the uv executable to bundle into the release."""
    found = shutil.which("uv")
    if not found:
        raise FileNotFoundError("Could not find 'uv' on PATH.")
    candidate = Path(found).resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"uv executable not found: {candidate}")
    if sys.platform == "win32" and candidate.suffix.lower() != ".exe":
        raise ValueError(f"Expected a .exe file for uv on Windows, got: {candidate}")
    return candidate


def build_frontend(frontend_dir: Path) -> None:
    """Run `pnpm build` inside frontend_dir."""
    pnpm = shutil.which("pnpm") or shutil.which("pnpm.cmd")
    if not pnpm:
        raise FileNotFoundError("Could not find 'pnpm' on PATH to build the frontend.")

    cmd = [pnpm, "build"]
    if sys.platform == "win32" and Path(pnpm).suffix.lower() in {".cmd", ".bat"}:
        comspec = os.environ.get("ComSpec", "cmd.exe")
        cmd = [comspec, "/c", pnpm, "build"]

    print(f"> {' '.join(cmd)} (cwd={frontend_dir})", flush=True)
    subprocess.run(cmd, cwd=frontend_dir, check=True)


def write_text_crlf(path: Path, content: str) -> None:
    """Write UTF-8 text without BOM and with Windows CRLF line endings."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(normalized)


def _create_zip(stage_dir: Path, zip_path: Path) -> None:
    """Create a ZIP archive containing stage_dir under its directory name."""
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()
    if zip_path.exists():
        zip_path.unlink()

    base_parent = stage_dir.parent
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(stage_dir.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(base_parent).as_posix())
    os.replace(tmp_zip, zip_path)


def package_release(
    repo_root: Path = REPO_ROOT,
    output_dir: Path = REPO_ROOT / "build",
) -> tuple[Path, Path]:
    """Assemble the portable release directory and ZIP archive."""
    backend_dir = repo_root / "backend"
    frontend_dir = repo_root / "frontend"
    release_dir = repo_root / "scripts" / "release"

    version = read_version(backend_dir / "pyproject.toml")
    uv_exe = find_uv_exe()
    build_frontend(frontend_dir)

    frontend_dist = frontend_dir / "dist"
    if not (frontend_dist / "index.html").is_file():
        raise FileNotFoundError(f"Built frontend not found at {frontend_dist / 'index.html'}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    package_name = f"better-diffusion-ui-{version}-windows-x64"
    stage_dir = output_dir / "Better Diffusion UI"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    app_dir = stage_dir / "app"
    app_dir.mkdir()

    # Bundle uv.exe
    bin_dir = app_dir / "bin"
    bin_dir.mkdir()
    shutil.copy2(uv_exe, bin_dir / "uv.exe")

    # Copy backend manifests, installer, and package source (no .venv, no __pycache__)
    stage_backend = app_dir / "backend"
    stage_backend.mkdir()
    for filename in BACKEND_FILES:
        src = backend_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Required backend file not found: {src}")
        shutil.copy2(src, stage_backend / filename)

    shutil.copytree(
        backend_dir / "better_diffusion_ui",
        stage_backend / "better_diffusion_ui",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )

    # Copy built frontend static assets
    shutil.copytree(frontend_dist, app_dir / "frontend" / "dist")

    for filename in LICENSE_FILES:
        shutil.copy2(repo_root / filename, app_dir / filename)
    shutil.copy2(repo_root / GEIST_LICENSE, app_dir / "Geist-OFL.txt")

    # Copy launcher scripts and write end-user README (UTF-8 without BOM, CRLF)
    for filename in LAUNCHER_FILES:
        src = release_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Required launcher script not found: {src}")
        write_text_crlf(stage_dir / filename, src.read_text(encoding="utf-8-sig"))
    write_text_crlf(stage_dir / "README.txt", README_TXT)

    zip_path = output_dir / f"{package_name}.zip"
    _create_zip(stage_dir, zip_path)
    return stage_dir, zip_path


def main() -> None:
    stage_dir, zip_path = package_release()
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Staged directory: {stage_dir}")
    print(f"ZIP archive:      {zip_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
