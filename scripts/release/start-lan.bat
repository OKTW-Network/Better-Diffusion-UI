@echo off
setlocal EnableExtensions
call "%~dp0start.bat" --host 0.0.0.0 %*
exit /b %ERRORLEVEL%
