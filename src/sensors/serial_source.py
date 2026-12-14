"""ESP32 serial connection with port auto-detection (CLAUDE.md §34).

Never hard-codes a COM port. Detection order:
  1. config serial.port if not "AUTO"
  2. ports whose USB VID matches common ESP32 USB-UART bridges (CP210x, CH340/CH9102, FTDI, ESP32-S2/S3 native)
  3. interactive selection from the list of available ports (only when interactive=True)
"""
from __future__ import annotations

import re
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pragma: no cover
    serial = None
    list_ports = None

# The only commands the dashboard may forward to the ESP32 (firmware >= 1.2.0 for PUMP RUN).
PUMP_COMMAND = re.compile(r"PUMP (RUN [1-9][0-9]{0,2}|STOP|RESET)")

ESP32_USB_VIDS = {0x10C4: "Silicon Labs CP210x", 0x1A86: "WCH CH340/CH9102", 0x0403: "FTDI",
                  0x303A: "Espressif native USB"}


def available_ports() -> list:
    if list_ports is None:
        return []
    return sorted(list_ports.comports(), key=lambda p: p.device)


def detect_esp32_port() -> str | None:
    candidates = [p for p in available_ports() if p.vid in ESP32_USB_VIDS]
    return candidates[0].device if len(candidates) >= 1 else None


def choose_port(configured: str = "AUTO", interactive: bool = False) -> str | None:
    if configured and configured.upper() != "AUTO":
        return configured
    port = detect_esp32_port()
    if port:
        return port
    ports = available_ports()
    if not interactive or not ports:
        return None
    print("ESP32 not auto-detected.\nAvailable ports:\n")
    for p in ports:
        print(f"  {p.device:8s} {p.description}")
    try:
        choice = input("\nSelect ESP32 port (blank = use mock sensors): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return choice or None


class SerialSensorSource:
    source = "real"

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0,
                 reconnect_interval: float = 5.0):
        if serial is None:
            raise RuntimeError("pyserial is not installed (pip install pyserial)")
        self.port, self.baudrate, self.timeout = port, baudrate, timeout
        self.reconnect_interval = reconnect_interval
        self._ser = None
        self._last_attempt = 0.0
        self.last_error: str | None = None
        self._open()

    def _open(self) -> bool:
        self._last_attempt = time.time()
        try:
            self._ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
            self.last_error = None
            return True
        except (serial.SerialException, OSError, ValueError) as exc:
            self._ser = None
            self.last_error = str(exc)
            return False

    def is_connected(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def describe(self) -> str:
        state = "connected" if self.is_connected() else f"DISCONNECTED ({self.last_error})"
        return f"ESP32 on {self.port} @ {self.baudrate} baud - {state}"

    def read_line(self, timeout: float = 1.0) -> str | None:
        if not self.is_connected():
            if time.time() - self._last_attempt >= self.reconnect_interval:
                self._open()
            else:
                time.sleep(min(timeout, 0.5))
            return None
        try:
            raw = self._ser.readline()
        except (serial.SerialException, OSError) as exc:
            self.last_error = f"read failed: {exc}"
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
            return None
        return raw.decode("utf-8", errors="replace") if raw else None

    def write_line(self, text: str) -> bool:
        """Send one command line to the ESP32 (e.g. "PUMP STOP"). False if not connected."""
        if not self.is_connected():
            return False
        try:
            self._ser.write((text.strip() + "\n").encode("ascii"))
            return True
        except (serial.SerialException, OSError) as exc:
            self.last_error = f"write failed: {exc}"
            return False

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
