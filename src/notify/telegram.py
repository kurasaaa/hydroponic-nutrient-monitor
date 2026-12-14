"""Optional Telegram alerts (phone notifications from the Pi).

Setup (once): talk to @BotFather in Telegram -> /newbot -> copy the token. Send any message
to your bot, then open https://api.telegram.org/bot<TOKEN>/getUpdates to read your chat id.
Then set environment variables (never in config.yaml / source code):
    TELEGRAM_BOT_TOKEN=123:abc     TELEGRAM_CHAT_ID=987654
and set alerts.telegram_enabled: true in config/config.yaml.

Sends a message when a warning first appears, then at most every min_repeat_minutes while it
persists. Sending happens in a background thread so the monitor never blocks or crashes.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str, min_repeat_minutes: float = 30):
        self.url = f"https://api.telegram.org/bot{token}"
        self.chat_id = chat_id
        self.repeat_s = min_repeat_minutes * 60
        self._last_sent: dict[str, float] = {}

    @classmethod
    def from_config(cls, cfg: dict):
        """Return (notifier | None, message)."""
        a = cfg.get("alerts", {})
        if not a.get("telegram_enabled"):
            return None, "Telegram alerts off (alerts.telegram_enabled: false)."
        token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
        if not token or not chat:
            return None, "WARNING: Telegram enabled but TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set."
        return cls(token, chat, a.get("min_repeat_minutes", 30)), "Telegram alerts on."

    def due(self, warnings: list[str], t: float | None = None) -> list[str]:
        """Warnings that should be sent now (new, or repeated after the cooldown)."""
        t = time.time() if t is None else t
        key = lambda w: w.split(" (")[0]  # "WATER LEVEL LOW (9.1 cm ...)" -> same warning
        active = {key(w) for w in warnings}
        for k in list(self._last_sent):
            if k not in active:          # cleared -> next occurrence is "new" again
                del self._last_sent[k]
        out = [w for w in warnings if t - self._last_sent.get(key(w), -1e18) >= self.repeat_s]
        for w in out:
            self._last_sent[key(w)] = t
        return out

    def check(self, warnings: list[str], photo: str | Path | None = None) -> None:
        msgs = self.due(warnings)
        if msgs:
            self.send("HYDROPONIC MONITOR\n" + "\n".join(f"- {m}" for m in msgs), photo)

    def send(self, text: str, photo: str | Path | None = None) -> None:
        threading.Thread(target=self._send, args=(text, photo), daemon=True).start()

    def _send(self, text: str, photo) -> None:
        try:
            import requests
            if photo and Path(photo).exists():
                with open(photo, "rb") as fh:
                    requests.post(f"{self.url}/sendPhoto", data={"chat_id": self.chat_id, "caption": text[:1000]},
                                  files={"photo": fh}, timeout=20)
            else:
                requests.post(f"{self.url}/sendMessage", data={"chat_id": self.chat_id, "text": text}, timeout=15)
        except Exception as exc:  # network down etc. - never crash the monitor
            print(f"WARNING: Telegram send failed ({type(exc).__name__}).")  # message text would contain the token URL
