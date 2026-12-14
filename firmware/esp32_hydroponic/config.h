#pragma once

#define SERIAL_BAUD            115200
#define SAMPLE_INTERVAL_MS     2000

#ifndef ENABLE_DS18B20
#define ENABLE_DS18B20 true
#endif
#ifndef ENABLE_BME280
#define ENABLE_BME280  true
#endif
#ifndef ENABLE_PH
#define ENABLE_PH      true
#endif
#ifndef ENABLE_TDS
#define ENABLE_TDS     true
#endif
#ifndef ENABLE_HCSR04
#define ENABLE_HCSR04  true
#endif

// ---------------------------------------------------------------- pins (ESP32 DevKit V1 / WROOM-32)
#define DS18B20_PIN            4    // 1-Wire data, 4.7 kOhm pull-up to 3.3 V
#define I2C_SDA_PIN            21   // BME280
#define I2C_SCL_PIN            22
#define PH_ADC_PIN             34   // ADC1 only (ADC2 is unusable when Wi-Fi is on). Input-only pin.
#define TDS_ADC_PIN            35   // ADC1, input-only pin
#define HCSR04_TRIG_PIN        5
#define HCSR04_ECHO_PIN        18   // !! HC-SR04 ECHO is 5 V: use a divider (e.g. 1k/2k) to 3.3 V !!

// ---------------------------------------------------------------- I2C addresses
#define BME280_ADDR_PRIMARY    0x76 // SDO -> GND
#define BME280_ADDR_ALT        0x77 // SDO -> VCC (tried automatically)

// ---------------------------------------------------------------- analog front-end
// The ESP32 ADC accepts 0 - ~3.1 V. It is NOT a 5 V input.
// If a module's output can exceed 3.1 V, place a resistor divider in between and set
// the ratio here: V_sensor = V_adc * DIVIDER_RATIO   (e.g. 10k over 20k -> 1.5).
#define PH_DIVIDER_RATIO       1.5f  // PLACEHOLDER - REQUIRES HARDWARE CALIBRATION
#define TDS_DIVIDER_RATIO      1.0f  // PLACEHOLDER - REQUIRES HARDWARE CALIBRATION
#define ADC_SAMPLES            31    // median-filtered samples per reading (odd number)

// ---------------------------------------------------------------- pH calibration
#define PH_SLOPE   -5.779f      // pH per VOLT (was -0.005779 per mV)
#define PH_OFFSET   26.2350f

// ---------------------------------------------------------------- TDS calibration
//  DFRobot Gravity TDS formula with 2 %/°C temperature compensation, then
//  multiplied by TDS_CALIBRATION_FACTOR (determined with a reference solution).
#define TDS_CALIBRATION_FACTOR 1.0f    // PLACEHOLDER - REQUIRES HARDWARE CALIBRATION
#define TDS_DEFAULT_TEMP_C     25.0f   // used when the DS18B20 reading is unavailable

// ---------------------------------------------------------------- water level (HC-SR04)
//  water_level_cm = SENSOR_TO_BOTTOM_CM - measured_distance_cm
#define SENSOR_TO_BOTTOM_CM    50.0f   // ROUGH ESTIMATE - REQUIRES HARDWARE CALIBRATION (measure your reservoir)
#define HCSR04_TIMEOUT_US      30000   // ~5 m max range; no echo -> null
#define HCSR04_SAMPLES         5       // median of N pings
#define SPEED_OF_SOUND_CM_PER_US 0.0343f

// ---------------------------------------------------------------- automatic top-up pump (relay)
//  The ESP32 itself runs the pump, so top-up keeps working when the laptop is off.
//  Both switches are OFF by default. Bring-up order (docs/HARDWARE_INTEGRATION.md):
//    1. ENABLE_PUMP_RELAY true, pump UNPLUGGED from the relay -> check the relay stays off
//       at boot, then send "PUMP TEST" (2 s on). Fix PUMP_RELAY_ACTIVE_LOW if inverted.
//    2. Calibrate SENSOR_TO_BOTTOM_CM and the two levels below.
//    3. Only then set ENABLE_AUTO_TOPUP true.
//  Serial commands: PUMP TEST (2 s on) | PUMP RUN <s> (on, capped at PUMP_MAX_RUN_MS) | PUMP STOP (off + lock) | PUMP RESET (clear lock)
#ifndef ENABLE_PUMP_RELAY
#define ENABLE_PUMP_RELAY      true    // enabled 2026-12-04 for dashboard pump control; false = GPIO 32 never touched
#endif
#ifndef ENABLE_AUTO_TOPUP
#define ENABLE_AUTO_TOPUP      false   // needs ENABLE_PUMP_RELAY and ENABLE_HCSR04
#endif
#define PUMP_RELAY_PIN         32
#define PUMP_RELAY_ACTIVE_LOW  true    // UNVERIFIED - most hobby relay boards switch on with LOW; check with PUMP TEST
#define PUMP_START_LEVEL_CM    10.0f   // PLACEHOLDER - REQUIRES CALIBRATION: start filling below this level
#define PUMP_STOP_LEVEL_CM     15.0f   // PLACEHOLDER - REQUIRES CALIBRATION: stop filling at this level
#define PUMP_LOW_CONFIRM       3       // consecutive low readings needed before starting (ignores ripples)
#define PUMP_MAX_RUN_MS        30000UL // safety: longest single fill; exceeded -> pump off + FAULT lock
#define PUMP_COOLDOWN_MS       300000UL // wait after each fill so the water settles (5 min)
#define PUMP_TEST_MS           2000UL  // "PUMP TEST" on-time

static_assert(PUMP_STOP_LEVEL_CM > PUMP_START_LEVEL_CM, "PUMP_STOP_LEVEL_CM must be above PUMP_START_LEVEL_CM");
static_assert(PUMP_STOP_LEVEL_CM < SENSOR_TO_BOTTOM_CM - 5.0f,
              "PUMP_STOP_LEVEL_CM must leave at least 5 cm between the water and the HC-SR04");
#if ENABLE_AUTO_TOPUP && !(ENABLE_PUMP_RELAY && ENABLE_HCSR04)
#error "ENABLE_AUTO_TOPUP needs ENABLE_PUMP_RELAY and ENABLE_HCSR04"
#endif

// ---------------------------------------------------------------- misc
#define REINIT_INTERVAL_MS     10000   // retry failed I2C sensors this often
