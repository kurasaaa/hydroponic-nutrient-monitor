"""Timestamp helpers. All timestamps are local time, ISO-8601, second resolution."""
from __future__ import annotations

from datetime import datetime

ISO_FMT = "%Y-%m-%dT%H:%M:%S"
FILE_FMT = "%Y%m%d_%H%M%S"


def now() -> datetime:
    return datetime.now().replace(microsecond=0)


def to_iso(dt: datetime) -> str:
    return dt.strftime(ISO_FMT)


def parse_iso(value) -> datetime | None:
    """Parse an ISO timestamp; return None when missing or invalid."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", ""))
    except ValueError:
        return None
