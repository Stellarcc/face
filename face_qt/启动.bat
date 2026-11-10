@echo off
chcp 65001 >nul
cd /d "%~dp0"

set PY=%~dp0.venv\Scripts\python.exe

if not exist "%PY%" (
    echo [ERROR] venv not found:
    echo   %PY%
    echo Please create it first:
    echo   D:\python3.11\python.exe -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install "opencv-python==4.11.0.86" numpy PyQt6 pillow -i https://pypi.org/simple
    pause
    exit /b 1
)

echo ============================================================
echo   Face Recognition System
echo ============================================================
echo.
echo   [1] Env check          (M0)
echo   [2] Device check       (M1)
echo   [3] Main app           (M2 detect)
echo   [4] Run all self-tests
echo   [0] Exit
echo.
set /p choice=Select: 

set PYTHONIOENCODING=utf-8
set PYTHONPATH=

if "%choice%"=="1" (
    "%PY%" tools\verify_env.py
)
if "%choice%"=="2" (
    "%PY%" device_check.py
)
if "%choice%"=="3" (
    "%PY%" app.py
)
if "%choice%"=="4" (
    echo --- M0 ---
    "%PY%" tools\verify_env.py
    echo --- M1 ---
    "%PY%" tools\test_m1.py
    echo --- M2 ---
    "%PY%" tools\test_m2.py
    echo --- GUI ---
    "%PY%" tools\test_gui.py
    echo --- E2E ---
    "%PY%" tools\test_e2e.py
)

if "%choice%"=="0" exit /b 0

echo.
pause
