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

set "MARKER=%APP%\backend\.venv\.setup-complete"
if not exist "%APP%\backend\.venv\Scripts\python.exe" goto :run_setup
if not exist "%MARKER%" goto :run_setup
set "PREV_ROOT="
set /p PREV_ROOT=<"%MARKER%"
if /i not "%PREV_ROOT%"=="%ROOT%" goto :run_setup
"%APP%\backend\.venv\Scripts\python.exe" -c "" >nul 2>&1
if errorlevel 1 goto :run_setup
goto :launch

:run_setup
call "%ROOT%setup.bat" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" exit /b %EXIT_CODE%

:launch
"%UV%" run --no-sync --project "%APP%\backend" better-diffusion-ui %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" goto :start_failed
echo.
echo Server stopped.
pause
exit /b 0

:start_failed
echo.
echo Server stopped with an error (exit code %EXIT_CODE%).
pause
exit /b %EXIT_CODE%
