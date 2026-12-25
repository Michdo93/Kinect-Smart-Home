"""Unsichtbare Schalter: Quader im Raum, die auf Punkte im Tiefenbild reagieren (Kapitel 22)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from .camera import KINECT_V1, Intrinsics
from .events import Event
from .geometry import RoomTransform


@dataclass
class Hotspot:
    name: str
    center: np.ndarray
    size: np.ndarray                 # Kantenlängen (m)
    min_points: int = 60
    hold: float = 1.5                # s bis "hold"
    dwell: float = 0.3               # s belegt bis "enter"
    release: float = 0.4             # s frei bis "leave"
    # Zustand
    active: bool = False
    _since: Optional[float] = None
    _free_since: Optional[float] = None
    _held: bool = False

    @classmethod
    def from_dict(cls, d):
        size = d.get("groesse", 0.25)
        size = np.array(size if isinstance(size, (list, tuple)) else [size] * 3, float)
        return cls(d["name"], np.array(d["mitte"], float), size, int(d.get("min_punkte", 60)),
                   float(d.get("halten", 1.5)), float(d.get("verweilen", 0.3)),
                   float(d.get("loslassen", 0.4)))

    def inside(self, pts):
        return np.all(np.abs(pts - self.center) <= self.size / 2, axis=1)

    def update(self, n, t) -> List[Event]:
        """n = Punkte über dem Grundwert. Hysterese: belegt ab min_points, frei unter der Hälfte."""
        out = []
        occupied = n >= self.min_points
        free = n < self.min_points / 2
        if not self.active:
            if occupied:
                self._since = t if self._since is None else self._since
                if t - self._since >= self.dwell - 1e-6:
                    self.active, self._held, self._free_since = True, False, None
                    out.append(Event(self.name, "enter", int(n), t, "hotspot"))
            else:
                self._since = None
        else:
            if free:
                self._free_since = t if self._free_since is None else self._free_since
                if t - self._free_since >= self.release - 1e-6:
                    self.active, self._since = False, None
                    out.append(Event(self.name, "leave", None, t, "hotspot"))
            else:
                self._free_since = None
                if not self._held and t - self._since >= self.dwell + self.hold - 1e-6:
                    self._held = True
                    out.append(Event(self.name, "hold", int(n), t, "hotspot"))
        return out


class HotspotDetector:
    def __init__(self, hotspots: List[Hotspot], room: RoomTransform,
                 intr: Intrinsics = KINECT_V1, step=2):
        self.hotspots = hotspots
        self.room = room
        self.step = step
        rx, ry = intr.rays()
        self._rx, self._ry = rx[::step, ::step], ry[::step, ::step]
        self.baseline = np.zeros(len(hotspots))
        self.last_counts = np.zeros(len(hotspots))

    @classmethod
    def from_config(cls, cfg, room, intr=KINECT_V1):
        hs = [Hotspot.from_dict(d) for d in (cfg.get("hotspots") or [])]
        return cls(hs, room, intr)

    def points(self, depth_mm):
        d = depth_mm[::self.step, ::self.step].astype(np.float32) / 1000.0
        m = d > 0
        z = d[m]
        cam = np.stack([self._rx[m] * z, self._ry[m] * z, z], axis=1)
        return self.room.to_room(cam)

    def counts(self, depth_mm):
        pts = self.points(depth_mm)
        return np.array([np.count_nonzero(h.inside(pts)) for h in self.hotspots], dtype=float)

    def learn(self, frames):
        """Grundwert je Hotspot: Median der Punktzahlen im leeren Raum."""
        self.baseline = np.median([self.counts(f) for f in frames], axis=0)
        return self.baseline_dict()

    def baseline_dict(self) -> Dict[str, int]:
        return {h.name: int(round(b)) for h, b in zip(self.hotspots, self.baseline)}

    def save_baseline(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(self.baseline_dict(), sort_keys=False),
                              encoding="utf-8")

    def load_baseline(self, path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not all(h.name in d for h in self.hotspots):
            return False
        self.baseline = np.array([float(d[h.name]) for h in self.hotspots])
        return True

    def process(self, depth_mm, t) -> List[Event]:
        n = np.maximum(0.0, self.counts(depth_mm) - self.baseline)
        self.last_counts = n
        out = []
        for h, c in zip(self.hotspots, n):
            out += h.update(c, t)
        return out
