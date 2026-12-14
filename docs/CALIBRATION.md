# Sensor calibration

Every constant below ships as **PLACEHOLDER — REQUIRES HARDWARE CALIBRATION**. Do not report
pH, TDS or water-level values in the paper until the relevant calibration has been done and
recorded. Record each calibration (date, solutions used, voltages measured, resulting
constants) in your lab notebook.

All constants live in `firmware/esp32_hydroponic/config.h`. Re-upload the firmware after
changing them. Sending `INFO` over serial prints the constants currently in use.

---

## 1. pH probe (two-point calibration)

The firmware converts voltage to pH linearly: `pH = PH_SLOPE × V + PH_OFFSET`.
Each packet includes `ph_voltage`, the voltage at the module output after the divider
correction. Use it for calibration.

1. Complete the voltage-safety check and set `PH_DIVIDER_RATIO` (see HARDWARE_INTEGRATION.md §2).
2. Rinse the probe in distilled water and blot it dry.
3. Place it in **pH 6.86 (or 7.00) buffer** and wait 1–2 minutes until `ph_voltage` is stable.
   Record it as **V₇**.
4. Rinse, then place it in **pH 4.00 buffer**, wait until stable, and record **V₄**.
5. Compute:
   ```
   PH_SLOPE  = (7.00 − 4.00) / (V₇ − V₄)      (use 6.86 instead of 7.00 if that buffer was used)
   PH_OFFSET = 7.00 − PH_SLOPE × V₇
   ```
6. Enter both values in `config.h`, re-upload, and verify with a third buffer (e.g. pH 9.18).
   The reading should be within ±0.1 pH.
7. Recalibrate every 1–2 weeks and whenever readings drift. Store the probe wet in storage solution.

Many PH-4502C boards also have a trim potentiometer that sets the pH-7 offset. Adjust it
before calibrating, not afterwards.

## 2. TDS probe

The firmware uses the DFRobot Gravity TDS polynomial with 2 %/°C temperature compensation
(using the DS18B20 reading, or 25 °C when that reading is missing), then multiplies by
`TDS_CALIBRATION_FACTOR`.

1. Prepare or buy a reference solution of known TDS (for example 707 ppm or 1413 µS/cm
   calibration solution, and note which conversion factor the manufacturer used).
2. Immerse the TDS probe *and* the DS18B20 in it, and wait until the reading is stable.
3. `TDS_CALIBRATION_FACTOR = reference_ppm / displayed_ppm` (with the factor set to 1.0 while measuring).
4. Enter it, re-upload, and verify.

TDS is an **approximate total** of dissolved ions. It is not a nitrogen measurement and
cannot distinguish the treatments. Use it only as context (CLAUDE.md §20).

## 3. Water level (HC-SR04)

`water_level_cm = SENSOR_TO_BOTTOM_CM − measured_distance`

1. Mount the sensor rigidly, facing straight down at the water surface, at least 3 cm above
   the maximum water level (it cannot measure closer than about 2 cm).
2. With the reservoir **empty**, read the distance: temporarily set `SENSOR_TO_BOTTOM_CM` to
   0 and read `water_level_cm` (it will be negative, and its magnitude is the distance). Or
   measure it with a ruler.
3. Set `SENSOR_TO_BOTTOM_CM` to that distance.
4. Fill to a known depth and check against a ruler.
5. In `config/config.yaml`, set `water_level: low_threshold_cm:` to the level at which you
   want the **WATER LEVEL LOW** warning. It is only a warning: nothing is automated.

## 4. Lighting (no light sensor in this build)

The BH1750 light sensor has been removed from this build, so illuminance is not measured
or logged. Lighting consistency depends entirely on the fixed lamp, blocked window light
and a consistent capture time (docs/DATA_COLLECTION.md §1). Write lighting changes in the
capture `--notes`.

## 5. DS18B20, BME280

These are factory-calibrated digital sensors and need no calibration constants. Do a sanity
check anyway: compare against a reference thermometer, and check that the BME280 pressure is
close to your local weather-station value corrected for altitude.
