@echo off
title TwinSight Client (:9999)
cd /d "%~dp0"

echo ========================================================
echo   TwinSight Client  (UDP/JPEG, port 9999)
echo   Target Server: see [Network] server_ip in config.ini
echo   Workspace    : %cd%
echo ========================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found in PATH!
    pause
    exit /b 1
)

echo Starting TwinSight Client...
python main.py
if errorlevel 1 (
    echo.
    echo [ERROR] Client exited with error code %errorlevel%
    pause
) else (
    echo.
    echo [INFO] Client stopped normally.
    pause
)
