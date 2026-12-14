"""Append-only CSV logging that survives locked files (e.g. the CSV is open in Excel).

If the target file cannot be written, rows are kept in memory and retried on the next
write. If the file stays locked, rows are diverted to a timestamped fallback file so
no data is lost and the program never crashes.
"""
from __future__ import annotations

import csv
import math
import threading
from pathlib import Path
from typing import Iterable, Mapping

from src.utils.timeutil import FILE_FMT, now

MAX_PENDING_BEFORE_FALLBACK = 20


def _fmt(value) -> str:
    if value is None:
        return "NaN"
    if isinstance(value, float):
        return "NaN" if math.isnan(value) else f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


class CsvLogger:
    def __init__(self, path: str | Path, columns: Iterable[str]):
        self.path = Path(path)
        self.columns = list(columns)
        self._pending: list[dict] = []
        self._lock = threading.Lock()
        self.fallback_path: Path | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._check_existing_header()

    def _check_existing_header(self) -> None:
        """If an existing file has a different header, start a new file instead of corrupting it."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        try:
            with open(self.path, "r", newline="", encoding="utf-8") as fh:
                header = next(csv.reader(fh), [])
        except OSError:
            return
        if header != self.columns:
            new = self.path.with_name(f"{self.path.stem}_{now().strftime(FILE_FMT)}{self.path.suffix}")
            print(f"WARNING: {self.path} has a different column layout; logging to {new} instead.")
            self.path = new

    def log(self, row: Mapping) -> bool:
        """Append one row. Returns True if it reached disk now, False if it was queued."""
        clean = {c: _fmt(row.get(c)) for c in self.columns}
        with self._lock:
            self._pending.append(clean)
            return self._flush()

    def _flush(self) -> bool:
        target = self.fallback_path or self.path
        try:
            new_file = not target.exists() or target.stat().st_size == 0
            with open(target, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.columns)
                if new_file:
                    writer.writeheader()
                writer.writerows(self._pending)
            self._pending.clear()
            return True
        except PermissionError:
            if len(self._pending) == 1 or len(self._pending) % 10 == 0:
                print(f"WARNING: {target} is locked (open in another program?). "
                      f"{len(self._pending)} row(s) queued in memory.")
            if self.fallback_path is None and len(self._pending) >= MAX_PENDING_BEFORE_FALLBACK:
                self.fallback_path = self.path.with_name(
                    f"{self.path.stem}_fallback_{now().strftime(FILE_FMT)}{self.path.suffix}")
                print(f"WARNING: switching to fallback log file {self.fallback_path}")
                return self._flush()
            return False
        except OSError as exc:
            print(f"WARNING: could not write {target}: {exc}. Row queued in memory.")
            return False
