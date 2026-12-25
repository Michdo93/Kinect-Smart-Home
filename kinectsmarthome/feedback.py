"""Rückmeldung über die LED: Bedeutungen statt Farben (Kapitel 14)."""

from __future__ import annotations

import time
from typing import Callable, List, Optional

SIGNALS = {"ok": ("green", 1.0), "deny": ("red", 1.0), "active": ("blink_green", 0.0),
           "alarm": ("blink_red_yellow", 0.0), "idle": ("yellow", 0.0), "off": ("off", 0.0)}


class Feedback:
    def __init__(self, set_led: Callable[[str], None], idle="idle", clock=time.monotonic):
        self.set_led = set_led
        self.idle = idle
        self.clock = clock
        self.current: Optional[str] = None
        self._until: Optional[float] = None


    def signal(self, name):
        color, dur = SIGNALS[name]
        self.set_led(color)
        self.current = name
        self._until = self.clock() + dur if dur > 0 else None

    def tick(self):
        """Regelmäßig aufrufen: kurze Signale enden nach ihrer Dauer."""
        if self._until is not None and self.clock() >= self._until:
            self.signal(self.idle)
