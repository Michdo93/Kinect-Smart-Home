"""Wiederholungen zählen: Kniebeugen, Arme heben (Kapitel 25)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from .events import Event
from .joints import J
from .posture import angle
from .skeleton import Skeleton


@dataclass
class Exercise:
    name: str
    metric: Callable[[Skeleton], float]
    low: float                  # unten (z. B. Knie gebeugt)
    high: float                 # oben (Bein gestreckt)
    inverted: bool = False      # kleinere Werte = „oben“


def knee_angle(sk: Skeleton) -> float:
    return float(np.nanmean([angle(sk[J.HIP_RIGHT], sk[J.KNEE_RIGHT], sk[J.ANKLE_RIGHT]),
                             angle(sk[J.HIP_LEFT], sk[J.KNEE_LEFT], sk[J.ANKLE_LEFT])]))


def hands_over_head(sk: Skeleton) -> float:
    """Kopfhöhe minus mittlere Handhöhe (m): negativ = Hände über dem Kopf."""
    return float(sk[J.HEAD][1] - (sk[J.HAND_LEFT][1] + sk[J.HAND_RIGHT][1]) / 2)


EXERCISES = {
    "kniebeuge": Exercise("kniebeuge", knee_angle, low=110.0, high=160.0),
    "arme_heben": Exercise("arme_heben", hands_over_head, low=0.10, high=-0.25, inverted=True),
}


class RepCounter:
    def __init__(self, ex: Exercise, goal: Optional[int] = None, new_series_after=30.0):
        self.ex, self.goal, self.new_series_after = ex, goal, new_series_after
        self.count: Dict[int, int] = {}
        self._down: Dict[int, bool] = {}
        self._last: Dict[int, float] = {}
        self.values: List[tuple] = []          # (t, Wert) für Diagramme

    def _is_low(self, v):
        return v >= self.ex.low if self.ex.inverted else v <= self.ex.low

    def _is_high(self, v):
        return v <= self.ex.high if self.ex.inverted else v >= self.ex.high

    def process(self, skeletons, t) -> List[Event]:
        out = []
        for sk in skeletons:
            sid = sk.id
            v = self.ex.metric(sk)
            self.values.append((t, v))
            if self.count.get(sid) and t - self._last.get(sid, t) > self.new_series_after:
                self.count[sid] = 0                 # neue Serie
                out.append(Event(self.ex.name, "reset", 0, t, "exercise", sid))
            if not self._down.get(sid) and self._is_low(v):
                self._down[sid] = True                          # unten angekommen
            elif self._down.get(sid) and self._is_high(v):
                self._down[sid] = False                         # wieder oben: eine Wiederholung
                n = self.count.get(sid, 0) + 1
                self.count[sid] = n
                self._last[sid] = t
                out.append(Event(self.ex.name, "count", n, t, "exercise", sid))
                if self.goal and n == self.goal:
                    out.append(Event(self.ex.name, "done", n, t, "exercise", sid))
        return out
