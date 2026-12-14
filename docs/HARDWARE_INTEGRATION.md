# Hardware integration guide

> Every step in this document **REQUIRES PHYSICAL HARDWARE VALIDATION**. None of the
> hardware has been tested by the software developer. Only the firmware *compilation* and
> the PC-side software (with simulated sensors) have been verified.

## 1. Pin configuration (ESP32 DevKit V1 / ESP32-WROOM-32)

All pins are set in `firmware/esp32_hydroponic/config.h`.

| Sensor | Sensor pin | ESP32 pin | Supply | Notes |
|---|---|---|---|---|
| DS18B20 (water temp) | DATA | **GPIO 4** | 3.3 V | **4.7 kΩ pull-up** from DATA to 3.3 V |
| BME280 (air T / RH / pressure) | SDA / SCL | **GPIO 21 / GPIO 22** | 3.3 V | I²C address 0x76 (or 0x77, detected automatically) |
| Analog pH module | Po (analog out) | **GPIO 34** (`PH_ADC_PIN`) | see §2 | ADC1, input-only pin |
| Analog TDS module | A (analog out) | **GPIO 35** (`TDS_ADC_PIN`) | 3.3 V | ADC1, input-only pin |
| HC-SR04 (water level) | TRIG | **GPIO 5** | 5 V | 3.3 V trigger is accepted by most modules |
| HC-SR04 | ECHO | **GPIO 18 through a voltage divider** | — | **ECHO is 5 V: divide it** (e.g. 1 kΩ series + 2 kΩ to GND) |
| Relay module (top-up pump) | IN | **GPIO 32** (`PUMP_RELAY_PIN`) | relay board's own supply | Only driven when `ENABLE_PUMP_RELAY` is true (see §7) |

All grounds (ESP32, sensors, 5 V supply) must be common.

ADC1 pins (32–39) are used deliberately: ADC2 cannot be used while Wi-Fi is active.

## 2. Voltage safety — read before connecting analog sensors

**The ESP32 ADC is not a 5 V input.** Its usable range with the configured 11 dB attenuation
is about 0–3.1 V, and more than 3.6 V on any pin can damage the chip.

Before connecting each analog module:

1. Power the module on its own (at the voltage you will use).
2. Measure its output with a multimeter across its full range. For pH, dip the probe in
   pH 4 and pH 9–10 buffers; for TDS, use dry air and your most concentrated solution.
3. If the output can exceed **3.0 V**, insert a resistor divider and set
   `PH_DIVIDER_RATIO` / `TDS_DIVIDER_RATIO` in `config.h` so that
   `V_sensor = V_adc × DIVIDER_RATIO`. For example, 10 kΩ (top) with 20 kΩ (bottom) gives 1.5.

Typical cases (verify your own modules):
- **PH-4502C style pH boards** are powered at 5 V and output about 2.5 V at pH 7. Their output
  rises in acid and can exceed 3.3 V, so **a divider is usually required.**
- **DFRobot Gravity TDS (SEN0244)**: 3.3–5.5 V supply, output 0–2.3 V, so it is safe to connect directly.

## 3. Bring up ONE sensor at a time

In `config.h`, set every `ENABLE_…` flag to `false` except the sensor under test:

```cpp
#define ENABLE_DS18B20 true
#define ENABLE_BME280  false
#define ENABLE_PH      false
#define ENABLE_TDS     false
#define ENABLE_HCSR04  false
```

Order: **ESP32 → DS18B20 → BME280 → pH → TDS → HC-SR04.**

For each sensor:

1. Wire only that sensor.
2. Upload the firmware (see §4).
3. Open the serial monitor at **115200 baud**. You should see:
   ```
   {"type":"boot","firmware":"1.0.0","bme280":"disabled",...}
   {"type":"info",...}
   {"type":"reading","uptime_ms":2004,"seq":0,"water_temp_c":23.94,"air_temp_c":null,...,"errors":[]}
   ```
4. Check that the value is plausible (hold the DS18B20 in your hand and watch it rise; breathe
   on the BME280 and watch humidity rise; and so on).
5. Check that `"errors":[]` is empty for the enabled sensor.
6. Enable the next sensor and repeat.
7. With the serial monitor closed, `python scripts/test_sensors.py` reads the ESP32 for 30 s
   and prints WORKING / INTERMITTENT / NO READING / DISABLED for every sensor.

Disabled or failed sensors always report `null`, which the PC logs as `NaN`. The firmware
never substitutes a value. A failed BME280 is re-initialised every 10 s, so
reconnecting it recovers without a reboot.

## 4. Uploading the firmware

**Option A — Arduino IDE 2.x**
1. Install the ESP32 board package: *Boards Manager → "esp32" by Espressif*.
2. Install the libraries from Library Manager: **OneWire**, **DallasTemperature**,
   **Adafruit BME280 Library**, **Adafruit Unified Sensor**.
3. Open `firmware/esp32_hydroponic/esp32_hydroponic.ino`.
4. Select *Tools → Board → ESP32 Dev Module* and the right COM port, then click **Upload**.

**Option B — PlatformIO (command line)**
```bat
.venv\Scripts\python.exe -m pip install platformio
cd firmware
..\.venv\Scripts\pio.exe run -t upload
..\.venv\Scripts\pio.exe device monitor -b 115200
```

If the upload hangs at `Connecting....`, hold the **BOOT** button on the ESP32 until writing starts.

## 5. Connecting to the PC software

1. Close the Arduino or PlatformIO serial monitor, because only one program can open the port.
2. Run `python scripts/run_system.py`.
3. The ESP32 is detected automatically by its USB-serial chip (CP210x, CH340/CH9102, FTDI or
   Espressif native USB). If detection fails, the program lists the available ports and asks
   you to choose. Alternatively, set `serial: port: "COM5"` in `config/config.yaml`.
4. The console shows `ESP32 serial connected: COMx @ 115200 baud`. The monitor panel shows
   `Sensors: ESP32 (real)`, and `logs/sensors/sensor_log.csv` receives rows with `source=real`.

If the ESP32 is unplugged while running, the software keeps going, retries every 5 s, and
reconnects automatically.

## 6. Serial protocol (reference)

- 115200 baud, 8N1, one JSON object per line (`\n`), every 2 s (`SAMPLE_INTERVAL_MS`).
- Reading packet fields: `water_temp_c, air_temp_c, humidity_pct, pressure_hpa, ph, tds_ppm,
   water_level_cm`, plus the diagnostics `ph_voltage, tds_voltage, hcsr04_distance_cm, uptime_ms, seq, errors`.
- Timestamps: the ESP32 has no clock, so **the PC stamps each packet on arrival.** Images and
  sensor rows therefore share one clock, which is what timestamp synchronisation needs.
- Sending the line `INFO` returns the active configuration and calibration constants.
- The PC rejects malformed lines, boot/info messages and out-of-range values without crashing.
  The rejection count is shown in the status line.
- Firmware 1.1.0 adds `pump` (disabled / manual / idle / filling / cooldown / fault), `pump_on`
  (relay state) and, when in fault, `pump_fault`. The PC logs the pump state in the `pump_state`
  column of `logs/sensors/sensor_log.csv`.

## 7. Automatic top-up pump (relay on GPIO 32)

The ESP32 itself decides when to top up, so it keeps working when the laptop is off. The PC
only shows and logs what the ESP32 reports (**TOP-UP PUMP RUNNING**, **TOP-UP FAILED**).

> **STATUS: code written and compiled. REQUIRES PHYSICAL HARDWARE VALIDATION.** Relay polarity,
> water-level calibration and the fill thresholds are all unverified. Both switches are OFF by default.

How it works (`firmware/esp32_hydroponic/config.h`):

| Setting | Default | Meaning |
|---|---|---|
| `ENABLE_PUMP_RELAY` | `false` | `false`: GPIO 32 is never touched. `true`: relay held OFF at boot, `PUMP TEST` allowed |
| `ENABLE_AUTO_TOPUP` | `false` | `true`: the ESP32 starts and stops the pump from the water level |
| `PUMP_RELAY_ACTIVE_LOW` | `true` | Most hobby relay boards switch ON with a LOW input. **Verify with step 1** |
| `PUMP_START_LEVEL_CM` | 10 | Start filling when the level stays below this (3 readings in a row). PLACEHOLDER |
| `PUMP_STOP_LEVEL_CM` | 15 | Stop filling at this level. PLACEHOLDER |
| `PUMP_MAX_RUN_MS` | 30 000 | Safety limit for one fill. Exceeded: pump OFF and **locked** (`fault`) |
| `PUMP_COOLDOWN_MS` | 300 000 | 5 min wait after each fill so the water settles |

Safety rules built in: the pump stops immediately if the level reading is lost while filling;
it never starts without three valid low readings; a fill that takes longer than
`PUMP_MAX_RUN_MS` (empty source tank, dead pump, sensor fallen off) locks the pump OFF until
you send `PUMP RESET` or restart the ESP32. `PUMP STOP` switches it off and locks it.

### Bring-up — in this order

1. **Relay polarity (pump NOT connected to the relay).**
   Set `ENABLE_PUMP_RELAY true` (leave `ENABLE_AUTO_TOPUP false`) and upload.
   - At boot the relay must stay **OFF** (no click, relay LED off).
   - Run `python scripts\test_sensors.py --pump-test`. The relay must click **ON for 2 s**, then OFF.
   - If it is the other way round (ON at boot, OFF during the test), set
     `PUMP_RELAY_ACTIVE_LOW false` and upload again.
2. **Water level.** Measure the HC-SR04 face to the reservoir bottom and set `SENSOR_TO_BOTTOM_CM`
   (currently 50, a rough estimate). Check `water_level_cm` against a ruler at two depths.
3. **Thresholds.** Set `PUMP_START_LEVEL_CM` / `PUMP_STOP_LEVEL_CM` for your reservoir. The stop
   level must stay at least 5 cm below the sensor (the firmware will not compile otherwise).
4. **Fill time.** Time how long your pump needs to raise the level from start to stop and set
   `PUMP_MAX_RUN_MS` to about 1.5 × that.
5. Connect the pump, set `ENABLE_AUTO_TOPUP true`, upload, and watch one full fill cycle
   with someone present before leaving it unattended.

Research note: topping up with plain water dilutes the nutrient solution. Every fill is
visible in `sensor_log.csv` (`pump_state = filling`), so report it with the experiment.
