@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_portable.ps1"
if %ERRORLEVEL% neq 0 (
    echo.
    pause
)
