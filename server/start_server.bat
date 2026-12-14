@echo off
title TwinSight Server (:9999)
cd /d "%~dp0"
set "PYTHONUNBUFFERED=1"

set "PY=%cd%\venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [WARN] local venv python not found, falling back to system python
    set "PY=python"
)

echo ============================================================
echo   TwinSight Server  (UDP/JPEG, port 9999)
echo   dir : %cd%
echo   py  : %PY%
echo ============================================================
echo.

"%PY%" server.py
set "RC=%errorlevel%"
echo.
echo [INFO] server exited with code %RC%
pause
