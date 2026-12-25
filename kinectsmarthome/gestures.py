"""Gesten im Körperkoordinatensystem: Wischen, Drücken, Kreis, Dimmen (Kapitel 10)."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .events import Event
from .joints import J

HANDS = {"right": J.HAND_RIGHT, "left": J.HAND_LEFT}


def body_frame(sk):
    o = sk[J.SHOULDER_CENTER]
    right = sk[J.SHOULDER_RIGHT] - sk[J.SHOULDER_LEFT]
    right[1] = 0.0
    right = right / np.linalg.norm(right)
    up = np.array([0.0, 1.0, 0.0])
    # „vorn“ = right × up. (Weil unsere Raumachsen gespiegelt sind – X rechts aus Sicht der
    # Kinect –, ist es nicht up × right wie im Mathebuch.)
    fwd = np.cross(right, up)
    return o, right, up, fwd


def to_body(sk, p):
    o, r, u, f = body_frame(sk)
    d = p - o
    return np.array([d @ r, d @ u, d @ f])     # rechts, oben, vorn (m)


class _History:
    """Handpositionen (Körperkoordinaten) der letzten Sekunden."""

    def __init__(self, seconds=2.5):
        self.seconds = seconds
        self.items: Deque[Tuple[float, np.ndarray]] = deque()

    def add(self, t, p):
        self.items.append((t, p))
        while self.items and t - self.items[0][0] > self.seconds:
            self.items.popleft()

    def since(self, t0):
        return [(t, p) for t, p in self.items if t >= t0]

    def clear(self):
        self.items.clear()


class SwipeDetector:
    name = "wischen"

    def __init__(self, min_dist=0.35, max_time=0.7, min_fwd=0.15, vertical=False, lock=0.8):
        self.min_dist, self.max_time, self.min_fwd = min_dist, max_time, min_fwd
        self.vertical, self.lock = vertical, lock
        self._locked_until = -1.0

    def update(self, hist: _History, t) -> Optional[Event]:
        if t < self._locked_until:
            return None
        win = hist.since(t - self.max_time)
        if len(win) < 4:
            return None
        P = np.array([p for _, p in win])
        if (P[:, 2] < self.min_fwd).any():            # ganze Bewegung vor dem Körper
            return None
        d = P[-1] - P[0]
        # Startpunkt: der am weitesten entfernte Punkt im Fenster in Bewegungsrichtung
        dx, dy = d[0], d[1]
        if abs(dx) >= self.min_dist and abs(dx) > 2 * abs(dy):
            kind = "right" if dx > 0 else "left"
            dist = abs(dx)
        elif self.vertical and abs(dy) >= self.min_dist and abs(dy) > 2 * abs(dx):
            kind = "up" if dy > 0 else "down"
            dist = abs(dy)
        else:
            return None
        self._locked_until = t + self.lock
        hist.clear()
        return Event(self.name, kind, round(float(dist), 2), t, "gesture")


class PushDetector:
    name = "druecken"

    def __init__(self, min_dist=0.25, max_time=0.45, end_fwd=0.35, lock=0.8):
        self.min_dist, self.max_time, self.end_fwd, self.lock = min_dist, max_time, end_fwd, lock
        self._locked_until = -1.0

    def update(self, hist: _History, t) -> Optional[Event]:
        if t < self._locked_until:
            return None
        win = hist.since(t - self.max_time)
        if len(win) < 4:
            return None
        P = np.array([p for _, p in win])
        d = P[-1] - P[0]
        if d[2] >= self.min_dist and abs(d[0]) < 0.4 * d[2] and abs(d[1]) < 0.4 * d[2] \
                and P[-1, 2] >= self.end_fwd:
            self._locked_until = t + self.lock
            hist.clear()
            return Event(self.name, "push", round(float(d[2]), 2), t, "gesture")
        return None


class CircleDetector:
    name = "kreis"

    def __init__(self, window=2.0, min_angle=320.0, min_ratio=0.3, max_radius_cv=0.25,
                 min_radius=0.06, lock=1.0):
        self.window, self.min_angle, self.min_ratio = window, min_angle, min_ratio
        self.max_radius_cv, self.min_radius, self.lock = max_radius_cv, min_radius, lock
        self._locked_until = -1.0

    def _check(self, P):
        xy = P[:, :2]
        c = xy.mean(axis=0)
        d = xy - c
        ev = np.linalg.eigvalsh(np.cov(d.T))
        if ev[1] <= 0 or ev[0] / ev[1] < self.min_ratio:      # Fläche statt Hin und Her
            return None
        r = np.linalg.norm(d, axis=1)
        if r.mean() < self.min_radius or r.std() / r.mean() > self.max_radius_cv:
            return None
        a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        total = float(np.degrees(a[-1] - a[0]))
        return total if abs(total) >= self.min_angle else None

    def update(self, hist: _History, t) -> Optional[Event]:
        if t < self._locked_until:
            return None
        win = hist.since(t - self.window)
        if len(win) < 15:
            return None
        P = np.array([p for _, p in win])
        if np.median(P[:, 2]) < 0.15:
            return None
        ts = np.array([tt for tt, _ in win])
        total = None
        for length in np.arange(0.8, self.window + 1e-6, 0.1):   # kürzere Fenster zuerst
            sel = ts >= t - length
            if sel.sum() >= 15:
                total = self._check(P[sel])
                if total is not None:
                    break
        if total is None:
            return None
        self._locked_until = t + self.lock
        hist.clear()
        # Winkel wächst gegen den Uhrzeigersinn (rechts, oben) aus Sicht der Person
        return Event(self.name, "ccw" if total > 0 else "cw", int(round(abs(total))), t,
                     "gesture")


class LevelDetector:
    """Dimmen: Hand über den Kopf und ruhig halten, Höhe einstellen, ruhig halten/fallen lassen."""

    name = "dimmen"

    def __init__(self, hold=0.8, still_m=0.06, done_hold=1.5, step=5, rate=4.0, back=0.4):
        self.hold, self.still_m, self.done_hold = hold, still_m, done_hold
        self.step, self.min_dt, self.back = step, 1.0 / rate, back
        self.active = False
        self._levels: Deque[Tuple[float, int]] = deque()
        self._last_report = (-1.0, None)
        self._abs: Deque[Tuple[float, np.ndarray]] = deque()

    def _still(self, t, seconds):
        pts = [p for tt, p in self._abs if tt >= t - seconds]
        if not pts or self._abs[0][0] > t - seconds + 1e-6:
            return False
        P = np.array(pts)
        return float(np.max(np.linalg.norm(P - P.mean(axis=0), axis=1))) <= self.still_m

    def update(self, sk, hand, t) -> List[Event]:
        p = sk[HANDS[hand]]
        self._abs.append((t, p.copy()))
        while self._abs and t - self._abs[0][0] > 2.0:
            self._abs.popleft()
        head, hip = sk[J.HEAD][1], sk[J.HIP_CENTER][1]
        out = []
        if not self.active:
            if p[1] > head and self._still(t, self.hold):
                self.active = True
                self._levels.clear()
                self._last_report = (t, None)
                out.append(Event(self.name, "start", None, t, "gesture", sk.id))
            return out
        frac = (p[1] - hip) / max(0.2, head - hip)
        level = int(np.clip(round(100 * frac / self.step) * self.step, 0, 100))
        self._levels.append((t, level))
        while self._levels and t - self._levels[0][0] > 3.0:
            self._levels.popleft()
        dropped = p[1] < hip + 0.05 or (len(self._abs) > 3 and
                                         self._abs[-4][1][1] - p[1] > 0.25)
        if dropped:
            past = [lv for tt, lv in self._levels if tt <= t - self.back]
            value = past[-1] if past else level
            self.active = False
            out.append(Event(self.name, "end", value, t, "gesture", sk.id))
            return out
        if self._still(t, self.done_hold):
            self.active = False
            out.append(Event(self.name, "end", level, t, "gesture", sk.id))
            return out
        t_last, lv_last = self._last_report
        if level != lv_last and t - t_last >= self.min_dt and lv_last is not None:
            self._last_report = (t, level)
            out.append(Event(self.name, "level", level, t, "gesture", sk.id))
        elif lv_last is None:
            self._last_report = (t, level)
        return out


class GestureRecognizer:
    """Alle eingebauten Gesten für alle Personen und beide Hände."""

    ALL = ("wischen", "druecken", "kreis", "dimmen")

    def __init__(self, enabled=None, hands=("right", "left"), swipe_vertical=False):
        self.enabled = set(enabled or self.ALL)
        self.hands = hands
        self.swipe_vertical = swipe_vertical
        self._state: Dict[tuple, dict] = {}

    def _for(self, pid, hand):
        key = (pid, hand)
        if key not in self._state:
            self._state[key] = {
                "hist": _History(),
                "wischen": SwipeDetector(vertical=self.swipe_vertical),
                "druecken": PushDetector(),
                "kreis": CircleDetector(),
                "dimmen": LevelDetector(),
            }
        return self._state[key]

    def update(self, skeletons, t) -> List[Event]:
        out = []
        for sk in skeletons:
            for hand in self.hands:
                st = self._for(sk.id, hand)
                pb = to_body(sk, sk[HANDS[hand]])
                st["hist"].add(t, pb)
                evs = []
                if "dimmen" in self.enabled:
                    evs += st["dimmen"].update(sk, hand, t)
                if st["dimmen"].active:
                    for e in evs:
                        e.extra["hand"] = hand
                    out += evs
                    continue                       # beim Dimmen keine anderen Gesten
                for name in ("wischen", "druecken", "kreis"):
                    if name in self.enabled:
                        e = st[name].update(st["hist"], t)
                        if e:
                            evs.append(e)
                for e in evs:
                    e.person = sk.id
                    e.extra["hand"] = hand
                out += evs
        return out
