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
rem Triton needs the MSVC environment to compile
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto :run_app
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :run_app
set "VS_PATH="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -utf8 -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_PATH=%%i"
if defined VS_PATH call "%VS_PATH%\VC\Auxiliary\Build\vcvars64.bat" >nul

:run_app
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
