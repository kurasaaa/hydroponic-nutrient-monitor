#include <Arduino.h>
#include <Wire.h>
#include <math.h>

#include "config.h"

#if ENABLE_DS18B20
#include <DallasTemperature.h>
#include <OneWire.h>
#endif
#if ENABLE_BME280
#include <Adafruit_BME280.h>
#endif

#define FIRMWARE_VERSION "1.2.0"

// ---------------------------------------------------------------- data model
struct BME280Data {
  float airTempC = NAN;
  float humidityPct = NAN;
  float pressureHpa = NAN;
};

struct SensorPacket {
  float waterTempC = NAN;
  BME280Data air;
  float ph = NAN;
  float phVoltage = NAN;
  float tdsPpm = NAN;
  float tdsVoltage = NAN;
  float waterLevelCm = NAN;
  float hcsr04DistanceCm = NAN;  // raw distance, for checking/calibrating the HC-SR04
  String errors;  // comma-separated quoted names of failed sensors
};

// ---------------------------------------------------------------- drivers
#if ENABLE_DS18B20
OneWire oneWire(DS18B20_PIN);
DallasTemperature ds18b20(&oneWire);
#endif
#if ENABLE_BME280
Adafruit_BME280 bme;
bool bmeOk = false;
#endif

// ---------------------------------------------------------------- top-up pump state
enum PumpState { PUMP_DISABLED, PUMP_MANUAL, PUMP_IDLE, PUMP_FILLING, PUMP_COOLDOWN, PUMP_FAULT };
const char *PUMP_STATE_NAMES[] = {"disabled", "manual", "idle", "filling", "cooldown", "fault"};
PumpState pumpState = PUMP_DISABLED;
bool relayOn = false;
unsigned long pumpSince = 0;      // when the current state began
unsigned long pumpTestUntil = 0;  // 0 = no manual test running
int pumpLowCount = 0;
const char *pumpFault = "";

unsigned long lastSample = 0;
unsigned long lastReinit = 0;
unsigned long seq = 0;

static void addError(SensorPacket &p, const char *name) {
  if (p.errors.length()) p.errors += ",";
  p.errors += "\"";
  p.errors += name;
  p.errors += "\"";
}

// ---------------------------------------------------------------- helpers
// Median-filtered ADC reading in volts at the ADC pin (factory-calibrated mV).
float readAdcVolts(uint8_t pin) {
  uint32_t samples[ADC_SAMPLES];
  for (int i = 0; i < ADC_SAMPLES; i++) {
    samples[i] = analogReadMilliVolts(pin);
    delayMicroseconds(200);
  }
  // insertion sort (small N)
  for (int i = 1; i < ADC_SAMPLES; i++) {
    uint32_t k = samples[i];
    int j = i - 1;
    while (j >= 0 && samples[j] > k) {
      samples[j + 1] = samples[j];
      j--;
    }
    samples[j + 1] = k;
  }
  return samples[ADC_SAMPLES / 2] / 1000.0f;
}

bool initBME280() {
#if ENABLE_BME280
  bmeOk = bme.begin(BME280_ADDR_PRIMARY, &Wire) || bme.begin(BME280_ADDR_ALT, &Wire);
  return bmeOk;
#else
  return false;
#endif
}

// ---------------------------------------------------------------- sensor reads
// Each function returns NAN on failure / when disabled. None of them can block forever.

float readWaterTemperature() {
#if ENABLE_DS18B20
  ds18b20.requestTemperatures();  // ~750 ms at 12-bit resolution
  float t = ds18b20.getTempCByIndex(0);
  // -127 = disconnected; 85.0 = power-on reset value (conversion did not happen)
  if (t == DEVICE_DISCONNECTED_C || t == 85.0f || t < -55.0f || t > 125.0f) return NAN;
  return t;
#else
  return NAN;
#endif
}

BME280Data readBME280() {
  BME280Data d;
#if ENABLE_BME280
  if (!bmeOk) return d;
  d.airTempC = bme.readTemperature();
  d.humidityPct = bme.readHumidity();
  d.pressureHpa = bme.readPressure() / 100.0f;
  if (isnan(d.airTempC) || d.pressureHpa < 300 || d.pressureHpa > 1200) {
    bmeOk = false;  // sensor dropped off the bus -> re-init later
    d = BME280Data();
  }
#endif
  return d;
}

// pH from the analog module. Also returns the sensor voltage for calibration.
float readPH(float *voltageOut) {
#if ENABLE_PH
  float v = readAdcVolts(PH_ADC_PIN) * PH_DIVIDER_RATIO;
  if (voltageOut) *voltageOut = v;
  if (v < 0.01f) return NAN;  // floating / disconnected input
  float ph = PH_SLOPE * v + PH_OFFSET;
  if (ph < 0.0f || ph > 14.0f) return NAN;
  return ph;
#else
  if (voltageOut) *voltageOut = NAN;
  return NAN;
#endif
}

// TDS (ppm, approximate) with temperature compensation. Also returns the sensor voltage.
float readTDS(float waterTempC, float *voltageOut) {
#if ENABLE_TDS
  float v = readAdcVolts(TDS_ADC_PIN) * TDS_DIVIDER_RATIO;
  if (voltageOut) *voltageOut = v;
  float t = isnan(waterTempC) ? TDS_DEFAULT_TEMP_C : waterTempC;
  float compV = v / (1.0f + 0.02f * (t - 25.0f));
  float tds = (133.42f * compV * compV * compV - 255.86f * compV * compV + 857.39f * compV) * 0.5f;
  tds *= TDS_CALIBRATION_FACTOR;
  if (tds < 0.0f || tds > 5000.0f) return NAN;
  return tds;
#else
  if (voltageOut) *voltageOut = NAN;
  return NAN;
#endif
}

// Water level (cm). Also returns the raw sensor-to-water distance for calibration.
float readWaterLevel(float *distanceOut) {
  if (distanceOut) *distanceOut = NAN;
#if ENABLE_HCSR04
  float d[HCSR04_SAMPLES];
  int n = 0;
  for (int i = 0; i < HCSR04_SAMPLES; i++) {
    digitalWrite(HCSR04_TRIG_PIN, LOW);
    delayMicroseconds(2);
    digitalWrite(HCSR04_TRIG_PIN, HIGH);
    delayMicroseconds(10);
    digitalWrite(HCSR04_TRIG_PIN, LOW);
    unsigned long us = pulseIn(HCSR04_ECHO_PIN, HIGH, HCSR04_TIMEOUT_US);
    if (us > 0) d[n++] = us * SPEED_OF_SOUND_CM_PER_US / 2.0f;
    delay(30);  // let echoes die out
  }
  if (n == 0) return NAN;
  for (int i = 1; i < n; i++) {
    float k = d[i];
    int j = i - 1;
    while (j >= 0 && d[j] > k) {
      d[j + 1] = d[j];
      j--;
    }
    d[j + 1] = k;
  }
  float distance = d[n / 2];
  if (distance < 2.0f) return NAN;  // below HC-SR04 minimum range
  if (distanceOut) *distanceOut = distance;
  float level = SENSOR_TO_BOTTOM_CM - distance;
  return level < 0 ? 0.0f : level;
#else
  return NAN;
#endif
}

// ---------------------------------------------------------------- top-up pump
void relayWrite(bool on) {
#if ENABLE_PUMP_RELAY
  digitalWrite(PUMP_RELAY_PIN, (on != PUMP_RELAY_ACTIVE_LOW) ? HIGH : LOW);
  relayOn = on;
#else
  (void)on;
#endif
}

void pumpSetState(PumpState s) {
  pumpState = s;
  pumpSince = millis();
  pumpLowCount = 0;
}

void pumpStop(PumpState next, const char *fault = "") {
  relayWrite(false);
  pumpTestUntil = 0;
  pumpFault = fault;
  pumpSetState(next);
}

// Called once per sensor sample with the newest water level.
void pumpOnSample(float levelCm) {
#if ENABLE_AUTO_TOPUP
  bool valid = !isnan(levelCm);
  if (pumpState == PUMP_IDLE) {
    pumpLowCount = (valid && levelCm < PUMP_START_LEVEL_CM) ? pumpLowCount + 1 : 0;
    if (pumpLowCount >= PUMP_LOW_CONFIRM) {
      pumpTestUntil = 0;
      relayWrite(true);
      pumpSetState(PUMP_FILLING);
    }
  } else if (pumpState == PUMP_FILLING) {
    if (!valid) pumpStop(PUMP_COOLDOWN);  // lost the level while filling: never pump blind
    else if (levelCm >= PUMP_STOP_LEVEL_CM) pumpStop(PUMP_COOLDOWN);
  }
#else
  (void)levelCm;
#endif
}

// Called every loop: time-based safety limits.
void pumpTick(unsigned long nowMs) {
  if (pumpState == PUMP_FILLING && nowMs - pumpSince >= PUMP_MAX_RUN_MS) {
    pumpStop(PUMP_FAULT, "max_run_time");  // source tank empty, pump/sensor fault, or leak
  } else if (pumpState == PUMP_COOLDOWN && nowMs - pumpSince >= PUMP_COOLDOWN_MS) {
    pumpSetState(PUMP_IDLE);
  }
  if (pumpTestUntil && (long)(nowMs - pumpTestUntil) >= 0) {
    pumpTestUntil = 0;
    if (pumpState != PUMP_FILLING) relayWrite(false);
  }
}

static void sendAck(const String &cmd, const char *result) {
  Serial.println("{\"type\":\"ack\",\"cmd\":\"" + cmd + "\",\"result\":\"" + result + "\"}");
}

void pumpCommand(String cmd) {
  cmd.toUpperCase();
  if (!cmd.startsWith("PUMP")) return;
#if ENABLE_PUMP_RELAY
  if (cmd == "PUMP TEST") {
    if (pumpState == PUMP_FILLING) return sendAck(cmd, "ignored: pump is filling");
    relayWrite(true);
    pumpTestUntil = millis() + PUMP_TEST_MS;
    sendAck(cmd, "relay on for 2 s");
  } else if (cmd.startsWith("PUMP RUN ")) {
    // manual run from the dashboard; capped at PUMP_MAX_RUN_MS so a lost "stop" can never flood
    long sec = cmd.substring(9).toInt();
    if (pumpState == PUMP_FAULT) return sendAck(cmd, "ignored: pump locked; send PUMP RESET first");
    if (pumpState == PUMP_FILLING) return sendAck(cmd, "ignored: pump is filling");
    if (sec <= 0) return sendAck(cmd, "ignored: seconds must be > 0");
    unsigned long ms = min((unsigned long)sec * 1000UL, PUMP_MAX_RUN_MS);
    relayWrite(true);
    pumpTestUntil = millis() + ms;
    sendAck(cmd, "relay on");
  } else if (cmd == "PUMP STOP") {
    pumpStop(PUMP_FAULT, "stopped_by_user");
    sendAck(cmd, "pump off and locked; send PUMP RESET to unlock");
  } else if (cmd == "PUMP RESET") {
    pumpStop(ENABLE_AUTO_TOPUP ? PUMP_IDLE : PUMP_MANUAL);
    sendAck(cmd, "unlocked");
  } else {
    sendAck(cmd, "unknown command");
  }
#else
  sendAck(cmd, "ignored: ENABLE_PUMP_RELAY is false in config.h");
#endif
}

// ---------------------------------------------------------------- output
static void appendField(String &s, const char *key, float v, int decimals) {
  s += ",\"";
  s += key;
  s += "\":";
  if (isnan(v) || isinf(v)) {
    s += "null";
  } else {
    s += String(v, decimals);
  }
}

void sendSensorPacket(const SensorPacket &p) {
  String s;
  s.reserve(440);
  s += "{\"type\":\"reading\",\"uptime_ms\":";
  s += String(millis());
  s += ",\"seq\":";
  s += String(seq++);
  appendField(s, "water_temp_c", p.waterTempC, 2);
  appendField(s, "air_temp_c", p.air.airTempC, 2);
  appendField(s, "humidity_pct", p.air.humidityPct, 2);
  appendField(s, "pressure_hpa", p.air.pressureHpa, 2);
  appendField(s, "ph", p.ph, 2);
  appendField(s, "tds_ppm", p.tdsPpm, 1);
  appendField(s, "water_level_cm", p.waterLevelCm, 2);
  appendField(s, "ph_voltage", p.phVoltage, 3);
  appendField(s, "tds_voltage", p.tdsVoltage, 3);
  appendField(s, "hcsr04_distance_cm", p.hcsr04DistanceCm, 2);
  s += ",\"pump\":\"";
  s += PUMP_STATE_NAMES[pumpState];
  s += "\",\"pump_on\":";
  s += relayOn ? "true" : "false";
  if (pumpState == PUMP_FAULT) {
    s += ",\"pump_fault\":\"";
    s += pumpFault;
    s += "\"";
  }
  s += ",\"errors\":[";
  s += p.errors;
  s += "]}";
  Serial.println(s);
}

void sendInfo() {
  String s = "{\"type\":\"info\",\"firmware\":\"" FIRMWARE_VERSION "\"";
  s += ",\"enabled\":{\"ds18b20\":" + String(ENABLE_DS18B20 ? "true" : "false");
  s += ",\"bme280\":" + String(ENABLE_BME280 ? "true" : "false");
  s += ",\"ph\":" + String(ENABLE_PH ? "true" : "false");
  s += ",\"tds\":" + String(ENABLE_TDS ? "true" : "false");
  s += ",\"hcsr04\":" + String(ENABLE_HCSR04 ? "true" : "false") + "}";
  s += ",\"ph_slope\":" + String(PH_SLOPE, 4) + ",\"ph_offset\":" + String(PH_OFFSET, 4);
  s += ",\"tds_calibration_factor\":" + String(TDS_CALIBRATION_FACTOR, 4);
  s += ",\"sensor_to_bottom_cm\":" + String(SENSOR_TO_BOTTOM_CM, 2);
  s += ",\"pump_relay\":" + String(ENABLE_PUMP_RELAY ? "true" : "false");
  s += ",\"auto_topup\":" + String(ENABLE_AUTO_TOPUP ? "true" : "false");
  s += ",\"pump_relay_active_low\":" + String(PUMP_RELAY_ACTIVE_LOW ? "true" : "false");
  s += ",\"pump_start_level_cm\":" + String(PUMP_START_LEVEL_CM, 1);
  s += ",\"pump_stop_level_cm\":" + String(PUMP_STOP_LEVEL_CM, 1);
  s += ",\"pump_max_run_ms\":" + String(PUMP_MAX_RUN_MS);
  s += ",\"calibration\":\"PLACEHOLDER - REQUIRES HARDWARE CALIBRATION unless edited\"}";
  Serial.println(s);
}

void handleSerialCommands() {
  static String line;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      line.trim();
      if (line.equalsIgnoreCase("INFO")) sendInfo();
      else pumpCommand(line);
      line = "";
    } else if (line.length() < 32) {
      line += c;
    }
  }
}

// ---------------------------------------------------------------- Arduino entry points
void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(200);
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);

#if ENABLE_DS18B20
  ds18b20.begin();
  ds18b20.setResolution(12);
  ds18b20.setWaitForConversion(true);
#endif
#if ENABLE_PH || ENABLE_TDS
  analogReadResolution(12);
#endif
#if ENABLE_PH
  analogSetPinAttenuation(PH_ADC_PIN, ADC_11db);  // ~0-3.1 V range
#endif
#if ENABLE_TDS
  analogSetPinAttenuation(TDS_ADC_PIN, ADC_11db);
#endif
#if ENABLE_HCSR04
  pinMode(HCSR04_TRIG_PIN, OUTPUT);
  pinMode(HCSR04_ECHO_PIN, INPUT);
  digitalWrite(HCSR04_TRIG_PIN, LOW);
#endif
#if ENABLE_PUMP_RELAY
  pinMode(PUMP_RELAY_PIN, OUTPUT);
  relayWrite(false);  // relay OFF before anything else
  pumpSetState(ENABLE_AUTO_TOPUP ? PUMP_IDLE : PUMP_MANUAL);
#endif
  bool bmeInit = initBME280();

  Serial.print("{\"type\":\"boot\",\"firmware\":\"" FIRMWARE_VERSION "\",\"bme280\":");
  Serial.print(ENABLE_BME280 ? (bmeInit ? "\"ok\"" : "\"not found\"") : "\"disabled\"");
#if ENABLE_DS18B20
  Serial.print(",\"ds18b20_count\":");
  Serial.print(ds18b20.getDeviceCount());
#endif
  Serial.println("}");
  sendInfo();
}

void loop() {
  handleSerialCommands();
  unsigned long nowMs = millis();
  pumpTick(nowMs);

  if (nowMs - lastReinit >= REINIT_INTERVAL_MS) {  // recover sensors that dropped off the bus
    lastReinit = nowMs;
#if ENABLE_BME280
    if (!bmeOk) initBME280();
#endif
  }

  if (nowMs - lastSample < SAMPLE_INTERVAL_MS) return;
  lastSample = nowMs;

  SensorPacket p;
  p.waterTempC = readWaterTemperature();
  if (ENABLE_DS18B20 && isnan(p.waterTempC)) addError(p, "ds18b20");
  p.air = readBME280();
  if (ENABLE_BME280 && isnan(p.air.airTempC)) addError(p, "bme280");
  p.ph = readPH(&p.phVoltage);
  if (ENABLE_PH && isnan(p.ph)) addError(p, "ph");
  p.tdsPpm = readTDS(p.waterTempC, &p.tdsVoltage);
  if (ENABLE_TDS && isnan(p.tdsPpm)) addError(p, "tds");
  p.waterLevelCm = readWaterLevel(&p.hcsr04DistanceCm);
  if (ENABLE_HCSR04 && isnan(p.waterLevelCm)) addError(p, "hcsr04");
  pumpOnSample(p.waterLevelCm);
  sendSensorPacket(p);
}
