"""Hardware sensor check: read the real ESP32 for a while and report each sensor's status.

    python scripts/test_sensors.py                 # auto-detect port, 30 s
    python scripts/test_sensors.py --port COM5 --seconds 60
    python scripts/test_sensors.py --pump-test     # also switch the top-up relay ON for 2 s

For each sensor it reports: WORKING / INTERMITTENT / NO READING / STUCK AT 0 / DISABLED,
plus min / mean / max, and the top-up pump state. Sends only INFO (and PUMP TEST if asked).
"""
import argparse
import json
import math
import statistics
import sys
import time

import _bootstrap  # noqa: F401  (adds project root to sys.path)
import serial
from serial.tools import list_ports

from src.sensors.packet import parse_packet

# packet field -> (label, firmware enable key, firmware error name, unit, note)
SENSORS = [
    ("water_temp_c", "DS18B20 water temperature", "ds18b20", "ds18b20", "C", ""),
    ("air_temp_c", "BME280 air temperature", "bme280", "bme280", "C", ""),
    ("humidity_pct", "BME280 humidity", "bme280", "bme280", "%", ""),
    ("pressure_hpa", "BME280 pressure", "bme280", "bme280", "hPa", ""),
    ("ph", "pH module", "ph", "ph", "", "PLACEHOLDER calibration"),
    ("tds_ppm", "TDS module", "tds", "tds", "ppm", "PLACEHOLDER calibration"),
    ("water_level_cm", "HC-SR04 water level", "hcsr04", "hcsr04", "cm", ""),
]
KNOWN_USB = ("CP210", "CH340", "CH910", "FTDI", "USB SERIAL", "ESPRESSIF", "USB JTAG")


def pick_port(arg):
    if arg:
        return arg
    ports = list(list_ports.comports())
    for p in ports:
        if any(k in (p.description or "").upper() for k in KNOWN_USB):
            return p.device
    print("ERROR: ESP32 not detected. Available ports:", ", ".join(p.device for p in ports) or "none")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--pump-test", action="store_true",
                    help="send PUMP TEST: relay ON for 2 s (unplug the pump the first time)")
    args = ap.parse_args()

    port = pick_port(args.port)
    if not port:
        return 1
    try:
        ser = serial.Serial(port, args.baud, timeout=1)
    except serial.SerialException as exc:
        print(f"ERROR: cannot open {port}: {exc}\nClose the Arduino/PlatformIO serial monitor and retry.")
        return 1

    print(f"Reading {port} @ {args.baud} for {args.seconds:.0f} s ...\n")
    boot, info, readings, errors_seen, rejected = None, None, [], {}, 0
    volts = {"ph_voltage": [], "tds_voltage": [], "hcsr04_distance_cm": []}
    time.sleep(0.5)
    ser.write(b"INFO\n")
    pump_test_at = time.time() + 6 if args.pump_test else None
    pump_states = []
    end = time.time() + args.seconds
    with ser:
        while time.time() < end:
            if pump_test_at and time.time() >= pump_test_at:
                pump_test_at = None
                print("\n>>> Sending PUMP TEST: the relay should click ON now and OFF after 2 s <<<\n")
                ser.write(b"PUMP TEST\n")
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                rejected += 1
                continue
            kind = obj.get("type")
            if kind == "boot":
                boot = obj
            elif kind == "info":
                info = obj
            elif kind == "ack":
                print(f"  ESP32 reply to {obj.get('cmd')}: {obj.get('result')}")
            elif kind == "reading":
                r, err = parse_packet(line)
                if r is None:
                    rejected += 1
                    continue
                readings.append(r)
                pump_states.append(r.pump_state)
                for vk in volts:
                    volts[vk].append(obj.get(vk))
                for e in obj.get("errors", []):
                    errors_seen[e] = errors_seen.get(e, 0) + 1
                print(f"  #{obj.get('seq')}: " + ", ".join(
                    f"{k}={'NaN' if math.isnan(v) else v}" for k, v in r.values.items())
                    + f", distance_cm={obj.get('hcsr04_distance_cm')}"
                    + (f", pump={r.pump_state}, relay_on={obj.get('pump_on')}" if r.pump_state else ""))

    print("\n" + "=" * 72)
    if boot:
        print("Boot message:", json.dumps(boot))
    enabled = (info or {}).get("enabled", {})
    if info:
        print("Firmware", info.get("firmware"), "| enabled:", enabled)
    print(f"Packets received: {len(readings)}   rejected: {rejected}")
    if not readings:
        print("ERROR: no sensor packets. Check the baud rate, the USB cable and that the firmware is uploaded.")
        return 1

    print("\n{:<28}{:<16}{:>10}{:>10}{:>10}{:>9}  {}".format(
        "Sensor", "Status", "min", "mean", "max", "valid", "note"))
    failing = 0
    for key, label, en_key, err_key, unit, note in SENSORS:
        vals = [r.values[key] for r in readings if not math.isnan(r.values[key])]
        n = len(readings)
        if enabled and not enabled.get(en_key, True):
            status = "DISABLED"
        elif not vals:
            status, failing = "NO READING", failing + 1
        elif len(vals) < n:
            status, failing = "INTERMITTENT", failing + 1
        elif key == "water_level_cm" and max(vals) == 0:
            # firmware clamps negative levels to 0: distance > SENSOR_TO_BOTTOM_CM
            status, failing = "STUCK AT 0", failing + 1
        else:
            status = "WORKING"
        if vals:
            row = (f"{min(vals):.2f}", f"{statistics.mean(vals):.2f}", f"{max(vals):.2f}")
        else:
            row = ("-", "-", "-")
        print("{:<28}{:<16}{:>10}{:>10}{:>10}{:>9}  {}".format(
            label, status, *row, f"{len(vals)}/{n}", (unit + " " + note).strip()))
    seen = sorted(set(s for s in pump_states if s))
    if seen:
        print("\nTop-up pump states seen:", ", ".join(seen))
        if any(s.startswith("fault") for s in seen):
            print("WARNING: pump FAULT - pump locked off. Check source tank, pump, HC-SR04; then PUMP RESET.")
    else:
        print("\nTop-up pump: not reported (firmware older than 1.1.0)")
    if errors_seen:
        print("\nFirmware error flags (count):", errors_seen)
    for vk, unit in (("ph_voltage", "V"), ("tds_voltage", "V"), ("hcsr04_distance_cm", "cm")):
        vs = [x for x in volts[vk] if x is not None]
        if vs:
            print(f"{vk}: min {min(vs):.3f} {unit}  mean {statistics.mean(vs):.3f} {unit}  max {max(vs):.3f} {unit}")
    print("\nWORKING = sensor answers. It does not prove the value is right: check that each value"
          "\nchanges when it should (e.g. move your hand under the HC-SR04) and calibrate.")
    return 0 if failing == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
