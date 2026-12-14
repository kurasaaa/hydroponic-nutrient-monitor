# Running on a Raspberry Pi 4B (8 GB)

The same code runs on the laptop and on the Pi. Nothing in `src/` has to be edited.
**REQUIRES PHYSICAL HARDWARE VALIDATION:** the Pi path was written and checked on Windows
only; it has not yet been run on a real Raspberry Pi.

## 1. What you need
- Raspberry Pi 4B, 8 GB, official 5 V / 3 A USB-C power supply (an undersized supply causes
  random webcam/ESP32 USB drop-outs).
- microSD card, 32 GB or more, flashed with **Raspberry Pi OS (64-bit)** using Raspberry Pi Imager.
  The 32-bit OS will not work: PyTorch has no 32-bit ARM build.
- The USB webcam and the ESP32 USB cable, plugged into the Pi's USB ports.
- Cooling (heatsink or fan). CNN inference and training run all 4 cores at full load.

## 2. Install
```bash
# copy the project folder to the Pi (USB stick, scp or git), then:
cd ~/hydrophonics
chmod +x setup.sh
./setup.sh              # system packages, .venv, requirements, tests
sudo reboot             # so the serial (dialout) and camera (video) permissions apply
```
Copy `models/` and `data/` along with the code if you want to keep the trained models and the dataset.

## 3. Run
```bash
cd ~/hydrophonics && source .venv/bin/activate
python scripts/test_sensors.py                 # check the ESP32 (port is auto-detected, usually /dev/ttyUSB0)
python scripts/run_system.py                   # full monitor
python scripts/run_system.py --mock-sensors    # without the ESP32 (SIMULATED values)
```
- **Pi desktop or VNC:** the preview window opens as it does on the laptop.
- **SSH / no monitor:** the scripts detect that there is no display and switch to console
  output (`--no-window`). `capture.py` needs the preview for interactive use. Over SSH, use
  scripted capture:
  `python scripts/capture.py --treatment CONTROL --week 1 --plant 4 --auto 3 --no-preview`

## 4. Autostart at boot (unattended monitoring)
```bash
./setup.sh --service
sudo systemctl start hydroponic
journalctl -u hydroponic -f        # live log
sudo systemctl stop hydroponic     # stop it (do this before running capture.py or test_sensors.py:
                                   # only one program can hold the ESP32 serial port)
sudo systemctl disable hydroponic  # turn autostart off
```
If the ESP32 is not connected, the service logs **SIMULATED** sensor values (`source=simulated`
in the CSV). Check the log before trusting an unattended run.

## 4b. Dashboard, alerts, time-lapse
- **Dashboard:** `python scripts/dashboard.py`, then open `http://hydro.local` (service, port 80; manual run: `:5050`) on a phone on the same
  Wi-Fi (or `http://<pi-ip>:5050`; `hostname -I` shows the IP). SSH: `ssh kurasa@hydro.local` on any network.
  Add another Wi-Fi: `sudo nmcli con add type wifi con-name NAME ifname wlan0 ssid SSID wifi-sec.key-mgmt wpa-psk wifi-sec.psk PASSWORD`. `./setup.sh --service` also installs it as
  `hydroponic-dashboard` (starts at boot). Charts load Chart.js from the internet. Without internet the
  values, photo and table still work.
- **Telegram alerts:** create a bot with @BotFather, then create `deploy/telegram.env` containing
  `TELEGRAM_BOT_TOKEN=...` and `TELEGRAM_CHAT_ID=...`, set `alerts.telegram_enabled: true` and run
  `sudo systemctl restart hydroponic`.
- **Time-lapse:** `python scripts/make_timelapse.py --every 60` writes `reports/figures/timelapse.mp4`.

## 5. Training
Training works on the Pi's CPU but takes much longer than on the laptop. **Recommended:** train on the
laptop (`python scripts/train_model.py --phase 2`), then copy `models/phase2/best_model.pt` to the
same folder on the Pi. The model file is the same on both machines.

The NPK YOLO model: train it on the laptop with `python scripts/train_yolo_npk.py`, then copy the whole
`models/yolo_npk/` folder. `best_ncnn_model/` is the fast Pi format (NCNN). If it is missing or fails to
load, the program falls back to `best.pt`.

## 6. Pi-specific troubleshooting
| Symptom | Fix |
|---|---|
| `Permission denied: /dev/ttyUSB0` | You skipped the reboot after `setup.sh`, or run `sudo usermod -aG dialout $USER` and reboot. |
| ESP32 not found | `ls /dev/ttyUSB* /dev/ttyACM*`. If one shows up, set `serial.port` in `config/config.yaml` to it. |
| Webcam not opened | `v4l2-ctl --list-devices`. Set `camera.device_index` to the webcam's `/dev/videoN` number. |
| Low frame rate / camera freezes | Lower `camera.width/height` to 640x480; use a powered USB hub if both devices draw a lot of current. |
| `Illegal instruction` / no torch wheel | You are on the 32-bit OS. Re-flash with the 64-bit OS. |
| Pi throttles (`vcgencmd get_throttled` ≠ `0x0`) | Better power supply and cooling. |
