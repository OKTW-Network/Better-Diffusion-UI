@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "ROOT=%~dp0"
set "APP=%ROOT%app"
set "UV=%APP%\bin\uv.exe"
set "PYTHONUTF8=1"
if not defined BETTER_DIFFUSION_UI_DATA set "BETTER_DIFFUSION_UI_DATA=%ROOT%data"
if not defined UV_PYTHON_INSTALL_DIR set "UV_PYTHON_INSTALL_DIR=%ROOT%runtime\python"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%ROOT%runtime\uv-cache"
if not defined UV_PYTHON_PREFERENCE set "UV_PYTHON_PREFERENCE=only-managed"

if not exist "%UV%" goto :missing_uv

set "MARKER=%APP%\backend\.venv\.setup-complete"
set "PREV_ROOT="
if exist "%MARKER%" set /p PREV_ROOT=<"%MARKER%"
if defined PREV_ROOT if /i not "%PREV_ROOT%"=="%ROOT%" goto :reset_venv
goto :after_reset_venv

:reset_venv
echo 偵測到程式資料夾位置已變更，正在重建虛擬環境...
rmdir /s /q "%APP%\backend\.venv"

:after_reset_venv
if exist "%MARKER%" del /f /q "%MARKER%"

echo 正在偵測顯示卡並安裝 Python 與 PyTorch，首次執行可能需要數分鐘...
"%UV%" run --no-project "%APP%\backend\install_torch.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" goto :setup_failed

>"%MARKER%" echo %ROOT%
exit /b 0

:missing_uv
echo 找不到內附的 uv 執行檔：%UV%
pause
exit /b 1

:setup_failed
echo.
echo 環境安裝失敗（錯誤代碼 %EXIT_CODE%）。
rem Keep an ASCII line between non-ASCII ones: cmd.exe misreads the second under chcp 65001
echo 若自動偵測失敗，可於命令提示字元手動指定顯示卡重試：
echo   setup.bat --gpu nvidia
echo   setup.bat --gpu amd
echo   setup.bat --gpu intel
pause
exit /b %EXIT_CODE%
