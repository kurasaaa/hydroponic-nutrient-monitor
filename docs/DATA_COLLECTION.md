# Webcam setup and Phase 2 dataset collection

## 1. Webcam setup (do once, then never change)

The model learns whatever is consistent in the images. If the camera, background or light
changes between treatments or weeks, the CNN can learn *those* differences instead of the plant.

| Item | Requirement |
|---|---|
| Camera | The same webcam for the whole study. Disable auto-zoom and face-tracking effects in the Windows camera settings |
| Height and angle | Fixed rig (tripod or clamp). Mark positions with tape. Top-down or fixed 45° |
| Field of view | The whole plant is visible with margin. The same plant position each time (mark the spot) |
| Background | Matte black (cloth or foam board), covering the full field of view |
| Lighting | A fixed lamp or LED panel at a fixed position. Block window light (blinds) or always capture at the same time of day |
| Resolution | 1280×720, set in `config/config.yaml → camera` |
| Camera index | If the wrong camera opens, change `camera.device_index` (0, 1, 2…) |

**Important:** the CNN only knows two answers, CONTROL and NITROGEN_WITHHELD. Shown a
non-plant scene (a person, an empty tray), it will still answer, sometimes with high
confidence. A consistent capture setup is what makes its output meaningful.

## 2. Plant identification

- Number the plants in each treatment: CONTROL plants P01, P02, …; N-withheld plants P01, P02, ….
  The software stores them as `CTRL_P01` and `NDEF_P01`, so the two P01s are different plants.
- Label each pot physically and keep the numbering for the whole study.
- **Use as many plants per treatment as practical.** The test set is made of whole plants
  (to prevent leakage), so with 6 plants per treatment only about 1 plant per treatment is
  tested. Aim for at least 10 plants per treatment if possible.

## 3. Capture session

```bat
.venv\Scripts\activate
python scripts\capture.py
```

- Live preview with timestamp, treatment, week, plant number and the latest sensor values.
- Keys: **SPACE** capture · **t** toggle treatment · **p/P** plant +1/−1 · **w/W** week +1/−1 · **q** quit.
- Every capture writes an image to `data/phase2/raw/control/` or `data/phase2/raw/nitrogen_withheld/`
  named like `CTRL_W02_P03_20260929_193501.jpg`, and appends a row to
  `data/phase2/metadata/image_metadata.csv`. Images are never overwritten.
- You can also start with values already set:
  `python scripts\capture.py --treatment NITROGEN_WITHHELD --week 3 --plant 1`

Recommended routine:
1. Start the capture program **with the ESP32 connected** so real sensor values are attached.
2. For each plant: place it on the marked spot, check the preview, set the plant number and
   treatment, then capture the same number of images (e.g. 3, rotating the pot 120° between them).
3. Capture at approximately the same time on each collection day.

## 4. Sensor data in the metadata

For each image the software stores the **closest sensor reading in time** plus
`sensor_timestamp`, `image_timestamp` and `timestamp_difference_seconds`.
- If no reading exists within 30 s (`sensors.max_sync_gap_seconds`), the sensor fields are
  written as `NaN`. No value is ever filled in.
- If the program was started with `--mock-sensors`, or fell back to mock mode because the
  ESP32 was not found, the metadata row has `sensor_source = simulated` and the notes say
  `SIMULATED SENSOR VALUES`. **These values are not measurements.** `check_dataset.py` flags them.

## 5. Before training on Phase 2

```bat
python scripts\check_dataset.py
```
It reports images per class and plant, missing metadata, duplicates, corrupt files, missing
sensor values, simulated-sensor rows and invalid timestamps. Fix the
problems, then:

```bat
python scripts\train_model.py --phase 2
```
(or set `project: phase: 2` in `config/config.yaml`, after which plain `train_model.py`,
`run_inference.py` and `run_system.py` use Phase 2).
