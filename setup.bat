@echo off
REM ============================================================
REM  Hydroponic Nutrient-Stress Detection System - Windows setup
REM  Creates .venv, installs dependencies, runs the test suite.
REM  Usage:   setup.bat          (CPU PyTorch - works everywhere)
REM           setup.bat cuda     (NVIDIA GPU PyTorch build, optional)
REM ============================================================
setlocal
cd /d "%~dp0"

set PY=
where py >nul 2>nul && (py -3.11 --version >nul 2>nul && set "PY=py -3.11")
if "%PY%"=="" (
    where python >nul 2>nul && set "PY=python"
)
if "%PY%"=="" (
    echo ERROR: Python not found. Install Python 3.10-3.12 from https://www.python.org/ and re-run.
    exit /b 1
)

echo [1/4] Creating virtual environment .venv with %PY% ...
if not exist ".venv\Scripts\python.exe" (
    %PY% -m venv .venv || (echo ERROR: venv creation failed. & exit /b 1)
)

echo [2/4] Upgrading pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip

if /I "%1"=="cuda" (
    echo [3/4] Installing CUDA build of PyTorch ...
    ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 || (echo ERROR: CUDA PyTorch install failed. & exit /b 1)
)

echo [3/4] Installing requirements ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo ERROR: dependency install failed. & exit /b 1)

echo [4/4] Running test suite ...
".venv\Scripts\python.exe" -m pytest -q tests
if errorlevel 1 (
    echo WARNING: some tests failed - see output above.
) else (
    echo All tests passed.
)

echo.
echo Setup complete. Activate the environment with:
echo     .venv\Scripts\activate
endlocal
