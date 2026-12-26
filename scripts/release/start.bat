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
rem Intel's triton-xpu needs MSVC (cl.exe, INCLUDE, LIB) on Windows and does not locate it automatically
if not exist "%APP%\backend\.venv\Lib\site-packages\triton\backends\intel\driver.py" goto :launch_server
if defined VCINSTALLDIR if defined INCLUDE if defined LIB goto :vcvars_existing

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" set "VSWHERE=%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :vcvars_missing

set "VS_INSTALL="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_INSTALL=%%i"
if not defined VS_INSTALL goto :vcvars_missing

set "VCVARS=%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" goto :vcvars_missing

echo Loading Visual Studio x64 environment: %VCVARS%
call "%VCVARS%" >nul
if errorlevel 1 goto :vcvars_failed
if defined VCToolsVersion echo   MSVC: %VCToolsVersion%
if defined WindowsSDKVersion echo   Windows SDK: %WindowsSDKVersion:\=%
goto :launch_server

:vcvars_existing
echo Using existing Visual Studio x64 environment: %VCINSTALLDIR%
if defined VCToolsVersion echo   MSVC: %VCToolsVersion%
if defined WindowsSDKVersion echo   Windows SDK: %WindowsSDKVersion:\=%
goto :launch_server

:vcvars_failed
echo Warning: vcvars64.bat exited with error %ERRORLEVEL%; torch.compile may be unavailable.
goto :launch_server

:vcvars_missing
echo Warning: Visual Studio x64 C++ Build Tools (vcvars64.bat) not found; torch.compile may be unavailable.

:launch_server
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
