"""Klatschen, Klopfen und laute Ereignisse erkennen (Kapitel 11)."""

from __future__ import annotations

from collections import deque
from typing import List, Optional

import numpy as np

from ..events import Event
from . import RATE
from .features import Highpass, level_dbfs

FRAME = 128                                 # 8 ms bei 16 kHz


class ClapDetector:
    def __init__(self, rise_db=22.0, max_len=0.10, min_bright=-8.0, double_min=0.15,
                 double_max=0.7, noise_seconds=2.0):
        self.rise_db, self.max_len, self.min_bright = rise_db, max_len, min_bright
        self.double_min, self.double_max = double_min, double_max
        self.hp = Highpass(1000.0, RATE)
        self._noise = deque(maxlen=int(noise_seconds * RATE / FRAME))
        self._prev = self._prev2 = -120.0
        self._peak_t: Optional[float] = None
        self._peak_db = -120.0
        self._bright = 0.0
        self._pending: Optional[float] = None    # erstes Klatschen, wartet auf ein zweites
        self._buf = np.zeros(0)
        self._t_buf = 0.0

    @property
    def noise_db(self) -> float:
        return float(np.median(self._noise)) if self._noise else -90.0

    def _clap(self, t) -> List[Event]:
        if self._pending is None:
            self._pending = t
            return []
        dt = t - self._pending
        if dt < self.double_min:                 # zu schnell: Echo
            return []
        first, self._pending = self._pending, None
        return [Event("klatschen", "double", 2, first, "audio")]

    def flush(self, t) -> List[Event]:
        """Ein wartendes einzelnes Klatschen nach 0,7 s melden."""
        if self._pending is not None and t - self._pending > self.double_max:
            first, self._pending = self._pending, None
            return [Event("klatschen", "single", 1, first, "audio")]
        return []

    def process(self, mono, t0) -> List[Event]:
        """Block (float, mono) ab Zeit t0 verarbeiten."""
        out = []
        if self._buf.size == 0:
            self._t_buf = t0
        self._buf = np.concatenate([self._buf, mono])
        while len(self._buf) >= FRAME:
            raw_frame, self._buf = self._buf[:FRAME], self._buf[FRAME:]
            t = self._t_buf
            self._t_buf += FRAME / RATE
            fr = self.hp(raw_frame)
            out += self.flush(t)
            db = level_dbfs(fr)                          # hochpassgefilterter Rahmen, 8 ms
            noise = self.noise_db
            if self._peak_t is None:
                if db > noise + self.rise_db and db > min(self._prev, self._prev2) + 12:
                    self._peak_t, self._peak_db = t, db
                    self._bright = db - level_dbfs(raw_frame)    # wie hell? (0 = nur Höhen)
                else:
                    self._noise.append(db)
            else:
                self._peak_db = max(self._peak_db, db)
                if db < max(noise + self.rise_db - 10, self._peak_db - 20):
                    if t - self._peak_t <= self.max_len:
                        if self._bright >= self.min_bright:
                            out += self._clap(self._peak_t)       # einzeln oder doppelt?
                        else:
                            out.append(Event("klopfen", "single", 1, self._peak_t, "audio"))
                    self._peak_t = None
                elif t - self._peak_t > self.max_len:             # zu lang: kein Knall
                    self._peak_t = None
            self._prev2, self._prev = self._prev, db
        return out


class LoudDetector:
    """laut:start, wenn der Pegel 0,3 s über der Schwelle liegt; laut:end darunter."""

    def __init__(self, threshold_db=-25.0, hold=0.3):
        self.threshold, self.hold = threshold_db, hold
        self._above_since: Optional[float] = None
        self.active = False

    def process(self, mono, t) -> List[Event]:
        db = level_dbfs(mono)
        out = []
        if db > self.threshold:
            self._above_since = t if self._above_since is None else self._above_since
            if not self.active and t - self._above_since >= self.hold:
                self.active = True
                out.append(Event("laut", "start", round(db, 1), t, "audio"))
        else:
            self._above_since = None
            if self.active:
                self.active = False
                out.append(Event("laut", "end", round(db, 1), t, "audio"))
        return out
