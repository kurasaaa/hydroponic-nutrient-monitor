#!/usr/bin/env bash
# ============================================================
#  Hydroponic Nutrient-Stress Detection System - Raspberry Pi / Linux setup
#  Target: Raspberry Pi 4B (8 GB) with Raspberry Pi OS 64-bit (Bookworm or newer).
#  Creates .venv, installs dependencies, runs the test suite.
#  Usage:   ./setup.sh             install + tests
#           ./setup.sh --service   also install the autostart service (systemd)
# ============================================================
set -e
cd "$(dirname "$0")"
ROOT="$(pwd)"

if [ "$(uname -m)" != "aarch64" ] && [ "$(uname -m)" != "x86_64" ]; then
    echo "ERROR: $(uname -m) detected. PyTorch needs a 64-bit OS."
    echo "       Re-flash the SD card with 'Raspberry Pi OS (64-bit)'."
    exit 1
fi

echo "[1/5] Installing system packages (needs sudo) ..."
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev libgl1 libglib2.0-0 v4l-utils

echo "[2/5] Serial + camera permissions for $USER (dialout, video) ..."
sudo usermod -aG dialout,video "$USER"

echo "[3/5] Creating virtual environment .venv ..."
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip

echo "[4/5] Installing requirements (PyTorch for ARM can take ~10 min) ..."
# The default PyPI torch on aarch64 is a CUDA build that crashes on the Pi 4 CPU ("Illegal instruction").
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/python -m pip install -r requirements.txt

echo "[5/5] Running test suite ..."
if .venv/bin/python -m pytest -q tests; then echo "All tests passed."; else echo "WARNING: some tests failed - see output above."; fi

if [ "$1" = "--service" ]; then
    echo "Installing systemd service 'hydroponic' (starts run_system.py at boot) ..."
    sed -e "s|__USER__|$USER|g" -e "s|__ROOT__|$ROOT|g" deploy/hydroponic.service \
        | sudo tee /etc/systemd/system/hydroponic.service > /dev/null
    sed -e "s|__USER__|$USER|g" -e "s|__ROOT__|$ROOT|g" deploy/hydroponic-dashboard.service         | sudo tee /etc/systemd/system/hydroponic-dashboard.service > /dev/null
    sudo systemctl daemon-reload
    sudo systemctl enable hydroponic hydroponic-dashboard
    echo "Enabled. Start now with:  sudo systemctl start hydroponic hydroponic-dashboard"
    echo "Dashboard:                http://$(hostname).local"
    echo "Watch the log with:       journalctl -u hydroponic -f"
fi

echo
echo "Setup complete. LOG OUT AND BACK IN (or reboot) so the dialout/video groups apply."
echo "Activate the environment with:  source .venv/bin/activate"
