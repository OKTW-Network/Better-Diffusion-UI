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
echo App folder location changed; rebuilding virtual environment...
rmdir /s /q "%APP%\backend\.venv"

:after_reset_venv
if exist "%MARKER%" del /f /q "%MARKER%"

echo Detecting GPU and installing Python and PyTorch. First run may take a few minutes...
"%UV%" run --no-project "%APP%\backend\install_torch.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" goto :setup_failed

>"%MARKER%" echo %ROOT%
exit /b 0

:missing_uv
echo Bundled uv executable not found: %UV%
pause
exit /b 1

:setup_failed
echo.
echo Environment setup failed (exit code %EXIT_CODE%).
echo If auto-detection failed, retry from Command Prompt with an explicit GPU:
echo   setup.bat --gpu nvidia
echo   setup.bat --gpu amd
echo   setup.bat --gpu intel
pause
exit /b %EXIT_CODE%
