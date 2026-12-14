# Troubleshooting

| Message / symptom | Cause | Fix |
|---|---|---|
| `ERROR: Model file not found. Run train_model.py first.` | No trained model for the configured phase | `python scripts\train_model.py` (Phase 1) or `--phase 2` |
| `WARNING: ESP32 not detected. Running in mock sensor mode (SIMULATED data).` | ESP32 unplugged, driver missing, or port busy | Plug it in; close the Arduino / PlatformIO serial monitor; install the CP210x or CH340 USB driver; or set `serial.port: "COMx"` in `config.yaml` |
| `could not open COMx: PermissionError` | Another program holds the port | Close the serial monitor or other scripts. Only one program may use the port |
| Sensor panel shows `NaN (unavailable)` for one sensor | Sensor disabled, disconnected or failed | Check `"errors":[...]` in the serial monitor; see HARDWARE_INTEGRATION.md §3 |
| `rejected packets` count keeps rising | Wrong baud rate or electrical noise | Baud must be 115200 on both sides; use a short USB cable; keep common ground |
| pH reads a constant 14 / NaN | Output above the ADC range or disconnected | Voltage-safety check, divider and `PH_DIVIDER_RATIO` (HARDWARE_INTEGRATION.md §2); calibrate |
| Water level `NaN` | No echo (sensor too close, angled, or ECHO not divided) | Mount at least 3 cm above max level, pointing straight down; check wiring |
| `Webcam index 0 could not be opened` | Camera busy (Teams, Zoom, browser), blocked by privacy settings, or wrong index | Close other camera apps; *Windows Settings → Privacy → Camera → allow desktop apps*; try `camera.device_index: 1` |
| Preview window doesn't appear | Running without a display | Use `--no-window` (console output only) |
| `... is locked (open in another program?) N row(s) queued` | A CSV is open in Excel | Close Excel. Rows are queued in memory, and after 20 rows they go to `*_fallback_<time>.csv`. Nothing is lost |
| `has a different column layout; logging to ..._<time>.csv instead` | An old CSV with other columns exists | Expected after software updates; the old file is kept untouched |
| `No Phase 1 images found` | Dataset not downloaded or prepared | `python scripts\download_dataset.py` then `python scripts\prepare_dataset.py` |
| Kaggle download fails | No internet, or Kaggle requires login | Download manually from kaggle.com/datasets/baronn/lettuce-npk-dataset and extract into `data\phase1\raw\` |
| `Class X has N image(s); at least 3 are needed` | Too few images | Collect more images |
| Warning `DATA LEAKAGE RISK` | No or too few plant IDs (fewer than 3 plants per class) | For Phase 2, capture more plants; plant IDs come from `capture.py` automatically |
| `could not load ImageNet weights` | First training run with no internet | Connect once (the weights are cached in `%USERPROFILE%\.cache\torch`), or train with `--no-pretrained` (lower accuracy) |
| Training is slow | CPU-only PyTorch | Normal (about 1–5 s per epoch for small datasets). For the GPU, run `setup.bat cuda` |
| Prediction is always the same class | Class imbalance or too little data | Look at balanced accuracy and the confusion matrix, not accuracy. Collect balanced data |
| Confident prediction on a non-plant image | The CNN has only two classes and no "not a plant" option | Expected. Use the fixed capture setup (DATA_COLLECTION.md) |
| Many `UNCERTAIN` results | Confidence below `model.confidence_threshold` | This is honest behaviour: the model is unsure. Improve the data; do not lower the threshold just to hide it |
| `ModuleNotFoundError` | Virtual environment not active | `.venv\Scripts\activate`, or run `setup.bat` again |

## Diagnostics

```bat
.venv\Scripts\python.exe -m pytest -q            :: full software self-test (about 2 minutes)
python -m serial.tools.list_ports -v              :: list serial ports
python scripts\run_system.py --mock-sensors       :: test everything except the ESP32
```
