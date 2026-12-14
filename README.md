# Hydroponic Nutrient-Stress Monitor

A hydroponic lettuce monitoring system. A webcam image is classified by a CNN, an ESP32
reads water and air sensors, and a Python application (laptop or Raspberry Pi 4B) logs
everything with synchronised timestamps, serves a web dashboard and sends Telegram alerts.
An optional relay on the ESP32 can top up the reservoir.

> Status: software complete and tested without hardware (67 automated tests). Sensor
> calibration constants are placeholders and the pump relay has not been checked on
> hardware (see [Limitations](#limitations-and-future-improvements)). Classifier results are
> pipeline checks on a very small public dataset, not research evidence.

## Project Overview

- **Study classifier (binary):** MobileNetV3-Small labels a plant photo `CONTROL` (complete
  nutrient solution) or `NITROGEN_WITHHELD`, or `UNCERTAIN` when confidence is below 0.70.
- **Demonstration classifier (4-class):** a YOLO11n-cls model labels FULLY_NUTRITIONAL /
  NITROGEN / PHOSPHORUS / POTASSIUM deficient. It runs next to the binary model on every capture.
- **Sensor hub:** an ESP32 reports water temperature, air temperature, humidity, pressure,
  pH, TDS and water level as JSON lines over USB serial.
- **Outputs are classification results**, not a biological diagnosis. pH and TDS are context
  values and do not diagnose nitrogen status.
- Nothing is actuated except the optional ESP32 top-up pump relay (fail-safe, see below).

## Engineering Background

Nutrient deficiency in hydroponic crops shows first as a change in leaf colour. The project
combines a camera classifier with logged reservoir and air conditions, so each photo is
stored together with the sensor reading nearest in time. The design choices stated in the
project files:

- Transfer learning (ImageNet MobileNetV3-Small, about 1.5 M parameters) suits a small
  dataset and runs on a laptop CPU or a Raspberry Pi.
- Augmentation is limited to small rotation, translation, scale, brightness and flip. There is
  no hue or saturation augmentation because leaf colour is the nitrogen signal.
- The Raspberry Pi has no analog inputs, so the ESP32 stays as the sensor hub and the Pi runs
  the camera, the models, logging, dashboard and alerts.
- Simulated sensor data is always labelled (`source=simulated`).

## Components and Hardware

| Part | Purpose | Notes from the project files |
|---|---|---|
| ESP32 DevKit V1 (ESP32-WROOM-32) | Sensor hub, runs pump logic | USB serial, 115200 baud |
| DS18B20 | Water temperature | 1-Wire, 4.7 kOhm pull-up |
| BME280 | Air temperature, humidity, pressure | I2C, address 0x76 or 0x77 |
| Analog pH module (PH-4502C style mentioned) | pH | Output may exceed 3.3 V, divider may be needed |
| Analog TDS module (DFRobot Gravity TDS SEN0244 mentioned) | TDS in ppm | 0-2.3 V output |
| HC-SR04 | Water level (distance to surface) | ECHO is 5 V, divider required |
| Relay module + pump | Optional reservoir top-up | Disabled-by-default auto mode |
| USB webcam | Plant images | 1280x720 capture; a UGREEN USB webcam was used on the Pi |
| Raspberry Pi 4B (8 GB) or Windows laptop | Runs the Python application | Pi needs 64-bit OS |

Wiring photos: `docs/images/circuit_diagram.png`, `docs/images/external_setup.png`.
Reasons for choosing individual parts: _Not documented in the project files._

## Software and Technologies

- Python 3.10-3.12: PyTorch / torchvision (MobileNetV3-Small), Ultralytics (YOLO11n-cls, ONNX/NCNN export), OpenCV, scikit-learn, pandas, matplotlib, PyYAML, pyserial, Flask, requests, kagglehub, pytest (`requirements.txt`).
- ESP32 firmware: C++ / Arduino framework, PlatformIO (`firmware/platformio.ini`) or Arduino IDE; libraries OneWire, DallasTemperature, Adafruit BME280, Adafruit Unified Sensor.
- Deployment: systemd units (`deploy/`), `setup.sh` (Raspberry Pi OS) and `setup.bat` (Windows).
- Public data: Kaggle dataset `baronn/lettuce-npk-dataset` (FNNPK).

## System Architecture

```mermaid
flowchart LR
  subgraph ESP32
    S1[DS18B20] --> FW
    S2[BME280] --> FW
    S3[pH / TDS ADC] --> FW
    S4[HC-SR04] --> FW
    FW[Firmware 1.2.0] --> R[Pump relay GPIO 32]
  end
  FW -- "JSON lines, USB serial" --> PY
  CAM[USB webcam] --> PY
  subgraph Host["Pi 4B / laptop"]
    PY[run_system.py Monitor] --> CNN[MobileNetV3 binary CNN]
    PY --> YOLO[YOLO11n-cls NPK]
    PY --> LM[Leaf metrics OpenCV]
    PY --> LOG[(CSV logs + images)]
    LOG --> DASH[Flask dashboard :5050]
    PY --> TG[Telegram alerts]
  end
  DASH -- "pump_request file" --> PY
  PY -- "PUMP RUN / STOP / RESET" --> FW
```

## Working Principle

1. The ESP32 samples sensors every 2 s and prints one JSON `reading` line (failed or disabled sensors report `null`).
2. The PC parses each line, stamps it on arrival (the ESP32 has no clock), rejects malformed or out-of-range values (stored as NaN) and appends valid rows to `logs/sensors/sensor_log.csv` with `source=real|simulated`.
3. Every `monitoring.inference_interval_seconds` (60 s) `run_system.py` captures a frame (or on demand via SPACE / dashboard button).
4. The frame goes through the binary CNN, the YOLO NPK model and the OpenCV leaf measures.
5. The nearest valid sensor reading within 30 s is attached to the image (`timestamp_difference_seconds`; NaN fields if none).
6. Prediction, sensor values and leaf measures are written to `logs/inference/inference_log.csv`; the image is saved.
7. Warnings (low water, pump running/fault, ESP32 silent) show on screen and the dashboard, and go to Telegram if enabled.
8. Dashboard pump buttons write `logs/inference/pump_request`; `run_system.py` forwards it to the ESP32 as a serial command.

## Circuit Connections and Pin Configuration

From `firmware/esp32_hydroponic/config.h`:

| Function | ESP32 pin | Notes |
|---|---|---|
| DS18B20 data | GPIO 4 | 4.7 kOhm pull-up to 3.3 V |
| BME280 SDA / SCL | GPIO 21 / 22 | I2C 0x76 (0x77 tried automatically) |
| pH analog in | GPIO 34 | ADC1, input only |
| TDS analog in | GPIO 35 | ADC1, input only |
| HC-SR04 TRIG | GPIO 5 | |
| HC-SR04 ECHO | GPIO 18 | via voltage divider (example in docs: 1k / 2k) |
| Pump relay IN | GPIO 32 | `PUMP_RELAY_ACTIVE_LOW true` (unverified) |

ADC1 pins are used on purpose (ADC2 is unusable with Wi-Fi). All grounds must be common. The
ESP32 ADC is not a 5 V input (about 0-3.1 V).

Serial protocol: one JSON object per line at 115200 baud. Reading fields: `water_temp_c, air_temp_c,
humidity_pct, pressure_hpa, ph, tds_ppm, water_level_cm, ph_voltage, tds_voltage, hcsr04_distance_cm,
pump, pump_on, errors`. Commands: `INFO`, `PUMP TEST`, `PUMP RUN <s>`, `PUMP STOP`, `PUMP RESET`.

## Control Logic and Algorithms

**pH** (`config.h`, `esp32_hydroponic.ino`): `pH = PH_SLOPE * V + PH_OFFSET` with `PH_SLOPE = -5.779`,
`PH_OFFSET = 26.235` (V = ADC volts x `PH_DIVIDER_RATIO` 1.5); results outside 0-14 or V < 0.01 give `null`.
Median of 31 ADC samples. Constants are placeholders.

**TDS**: DFRobot Gravity polynomial with 2 %/degC compensation:
```cpp
compV = v / (1.0f + 0.02f * (t - 25.0f));
tds = (133.42f*compV*compV*compV - 255.86f*compV*compV + 857.39f*compV) * 0.5f * TDS_CALIBRATION_FACTOR;
```
`TDS_CALIBRATION_FACTOR = 1.0` (placeholder); `t` defaults to 25 degC if the DS18B20 is unavailable.

**Water level**: `water_level_cm = SENSOR_TO_BOTTOM_CM - distance_cm`, `SENSOR_TO_BOTTOM_CM = 50` (rough estimate), median of 5 pings, 30 ms timeout.

**Pump state machine** (`disabled, manual, idle, filling, cooldown, fault`): auto top-up is off by default
(`ENABLE_AUTO_TOPUP false`). When on: start filling after 3 consecutive readings below 10 cm
(`PUMP_START_LEVEL_CM`), stop at 15 cm, cooldown 5 min, fault lock if a fill exceeds 30 s
(`PUMP_MAX_RUN_MS`) or if the level is lost mid-fill. `PUMP STOP` locks the pump until `PUMP RESET`.
Compile-time asserts keep stop level above start level and 5 cm clear of the sensor.

**Classification**: resize 224x224, ImageNet normalisation; `UNCERTAIN` below confidence 0.70
(YOLO NPK threshold 0.60). Training: AdamW with settings from `config.yaml` (lr 1e-4, weight decay 1e-4, batch 16,
30 epochs, early stopping patience 8 on validation loss, class-weighted loss, seed 42). When plant IDs exist, whole
plants are assigned to one split; otherwise the split is image-level with a printed DATA LEAKAGE RISK warning.
The test set is evaluated once at the end.

**Leaf measures** (`src/preprocessing/leaf_metrics.py`): green pixels in HSV (hue 25-95, saturation >= 40, value >= 40)
give `canopy_fraction`, `greenness_exg` (mean 2G-R-B on chromatic coordinates) and `mean_hue`. These are descriptive, not a nitrogen measurement.

**Image/sensor sync** (`src/sensors/sync.py`): nearest valid reading; none attached if the gap exceeds 30 s.

**Warnings** (`src/sensors/alerts.py`): `WATER LEVEL LOW` when the level is below `water_level.low_threshold_cm` (unset by default);
pump running and pump fault messages. Telegram repeats a warning at most every 30 min.

## Installation and Setup

Windows (Python 3.10-3.12):
```bat
setup.bat                       :: creates .venv, installs requirements, runs tests (setup.bat cuda for GPU torch)
.venv\Scripts\activate
```
Raspberry Pi OS 64-bit: `chmod +x setup.sh && ./setup.sh` (add `--service` to install the `hydroponic` and
`hydroponic-dashboard` systemd services), then reboot. Raspberry Pi notes:

- Use a 64-bit OS (PyTorch has no 32-bit ARM build), an official 5 V / 3 A supply (an undersized one causes USB drop-outs) and cooling. Reboot after `setup.sh` so the `dialout` (serial) and `video` (camera) group permissions apply.
- Run `python scripts/test_sensors.py` first, then `python scripts/run_system.py` (`--mock-sensors` gives SIMULATED values). Without a display the scripts switch to console output.
- Only one program can hold the ESP32 serial port: `sudo systemctl stop hydroponic` before running `capture.py` or `test_sensors.py`. `journalctl -u hydroponic -f` shows the live log. If the ESP32 is not connected the service logs SIMULATED values (`source=simulated` in the CSV).
- Train on the laptop and copy `models/phase2/best_model.pt` (or the whole `models/yolo_npk/` folder; `best_ncnn_model/` is the fast Pi format, with `best.pt` as fallback).
- Dashboard: `http://<pi-ip>:5050` for a manual run (the service uses port 80). Telegram: create a bot with @BotFather, put `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `deploy/telegram.env`, set `alerts.telegram_enabled: true`, then `sudo systemctl restart hydroponic`.
- Troubleshooting: `Permission denied: /dev/ttyUSB0` means reboot or `sudo usermod -aG dialout $USER`; ESP32 not found: `ls /dev/ttyUSB* /dev/ttyACM*` and set `serial.port` in `config/config.yaml`; webcam not opened: `v4l2-ctl --list-devices` and set `camera.device_index`; frame-rate problems: lower `camera.width/height` to 640x480; `vcgencmd get_throttled` other than `0x0` means a better supply or cooling is needed.

Firmware: `cd firmware && pio run -t upload` (or open `firmware/esp32_hydroponic/esp32_hydroponic.ino` in Arduino IDE). Edit `config.h` first.

Common commands (all accept `--help`; settings live in `config/config.yaml`):

| Task | Command |
|---|---|
| Download public data | `python scripts/download_dataset.py` |
| Prepare binary dataset | `python scripts/prepare_dataset.py` |
| Train binary model | `python scripts/train_model.py` (`--phase 2` for own data) |
| Train 4-class YOLO | `python scripts/train_yolo_npk.py` |
| Collect images | `python scripts/capture.py` |
| Check dataset | `python scripts/check_dataset.py` |
| Classify one photo | `python scripts/run_inference.py --image photo.jpg` |
| Full system | `python scripts/run_system.py` (`--mock-sensors` to simulate) |
| Check ESP32 sensors | `python scripts/test_sensors.py` |
| Dashboard | `python scripts/dashboard.py` then open `http://<host>:5050` |
| Time-lapse | `python scripts/make_timelapse.py --every 60` |

Telegram: set `alerts.telegram_enabled: true` and environment variables `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
(on the Pi, copy `deploy/telegram.env.example` to `deploy/telegram.env`, which is git-ignored).

**Sensor calibration** (constants in `firmware/esp32_hydroponic/config.h`; re-upload after changing; `INFO` over serial prints those in use). All ship as placeholders, so do not report pH, TDS or water-level values until calibrated.

- pH: `pH = PH_SLOPE * V + PH_OFFSET`. Read `ph_voltage` in pH 6.86 (or 7.00) buffer (V7) and pH 4.00 buffer (V4), then `PH_SLOPE = (7.00 - 4.00) / (V7 - V4)` and `PH_OFFSET = 7.00 - PH_SLOPE * V7`. Verify with a third buffer (pH 9.18, within +/-0.1) and recalibrate every 1-2 weeks.
- TDS: with `TDS_CALIBRATION_FACTOR` at 1.0, immerse the probe and the DS18B20 in a reference solution (for example 707 ppm), then `TDS_CALIBRATION_FACTOR = reference_ppm / displayed_ppm`. TDS is an approximate total of dissolved ions, not a nitrogen measurement.
- Water level: `water_level_cm = SENSOR_TO_BOTTOM_CM - measured_distance`. Mount the sensor facing straight down, at least 3 cm above the maximum level, set `SENSOR_TO_BOTTOM_CM` to the distance with the reservoir empty, and set `water_level.low_threshold_cm` in `config/config.yaml` for the low-level warning.
- DS18B20 and BME280 are factory-calibrated; sanity-check them against a reference thermometer.

**Not in the repository:** the datasets (`data/`, about 930 MB locally) and logs. Download the FNNPK images with
`download_dataset.py`. The committed models are `models/phase1/best_model.pt` (binary CNN) and
`models/yolo_npk/best.pt` plus its NCNN export; the ONNX copy and ImageNet base weights are re-created or re-downloaded.
Phase 2 data and model (`data/phase2`, `models/phase2`) do not exist yet.

## Testing and Validation

- **Automated:** `python -m pytest -q` (67 tests, hardware-free: dataset handling, training/inference, acquisition, sensor parsing and sync, system run with mock sensors, IoT features). Result when preparing this repository: 67 passed (the one `slow` end-to-end test was deselected for time).
- **Firmware:** compiles with PlatformIO in three environments (`esp32dev`, `all_sensors_disabled`, `auto_topup_check`).
- **Binary CNN, public data (pipeline validation only):** test split of 11 images (2 CONTROL, 9 NITROGEN_WITHHELD), accuracy 1.0. Only 12 usable CONTROL images exist, split is image-level, so leakage is possible; this is not a research result.
- **YOLO NPK model:** 31 test images, accuracy 0.935, balanced accuracy 0.95, macro F1 0.947. Trained on 203 unique FNNPK images (FN class has 12).
- **Local photos:** the original binary model labelled all 20 local healthy-lettuce photos NITROGEN_WITHHELD; after retraining with them as CONTROL they were predicted CONTROL. The author's notes warn the retrained model may be learning image source rather than leaf condition.
- **Hardware (measured):** the ESP32 on a PC sent valid packets with all sensors answering, and was run on a real Raspberry Pi with the dashboard and services. Sensor accuracy was not validated against reference instruments (reference-meter columns are blank). Relay polarity and auto top-up have not been tested on hardware.

## Limitations and Future Improvements

- pH and TDS use placeholder calibration; values are not valid measurements until calibrated.
- `SENSOR_TO_BOTTOM_CM` and pump start/stop levels need calibration to the real reservoir.
- Relay polarity (`PUMP_RELAY_ACTIVE_LOW`) unverified; auto top-up never enabled on hardware.
- No locally collected nitrogen-withheld images yet, so the binary model has no research-grade validation.
- The model always answers one of its classes, even for non-plant scenes. Consistent camera, background and lighting are required.
- Public data is tiny (12 CONTROL images); test metrics have wide uncertainty.
- Planned/next steps: collect Phase 2 data, run `check_dataset.py` and `train_model.py --phase 2`, calibrate sensors with reference solutions.

## Repository Structure

```
config/config.yaml          all adjustable settings
deploy/                     systemd units, telegram.env.example
docs/images/                wiring photos
firmware/                   ESP32 firmware (PlatformIO project + Arduino sketch, config.h)
models/                     phase1 binary CNN, yolo_npk (best.pt + NCNN export)
scripts/                    command-line entry points (train, capture, run_system, dashboard, ...)
src/                        data, preprocessing, training, inference, sensors, notify, utils
tests/                      pytest suite (hardware-free)
requirements.txt, environment.yml, pytest.ini, setup.sh, setup.bat
```
