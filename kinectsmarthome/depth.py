"""Tiefe: Rohwerte, Millimeter, Auflösung, Messfelder (Kapitel 2 und 5)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NO_VALUE = 0
RANGE_MM = (450, 6000)          # sinnvoller Messbereich der Kinect v1


def raw_to_mm(raw):
    """Rohwert (11 Bit) -> Millimeter nach der Näherung von Stéphane Magnenat."""
    raw = np.asarray(raw, dtype=np.float64)
    z = 123.6 * np.tan(raw / 2842.5 + 1.1863)
    return np.where((raw >= 2047) | (z <= 0), 0.0, z)


def mm_to_raw(z_mm):
    """Umkehrung von raw_to_mm(): Millimeter -> (gebrochener) Rohwert."""
    z = np.asarray(z_mm, dtype=np.float64)
    return 2842.5 * (np.arctan(z / 123.6) - 1.1863)


def step_mm(z_mm):
    """Abstand zweier Tiefenstufen bei z (Khoshelham/Elberink 2012): 2,85 mm · (z/1 m)²."""
    z = np.asarray(z_mm, dtype=np.float64) / 1000.0
    return 2.85 * z * z


@dataclass
class Measurement:
    distance_mm: float          # Median der gültigen Pixel
    valid_ratio: float          # Anteil gültiger Pixel im Feld
    spread_mm: float            # Interquartilsabstand
    n: int

    @property
    def ok(self) -> bool:
        return self.n > 0 and self.valid_ratio >= 0.5


def measure(depth_mm, center=None, size=21) -> Measurement:
    h, w = depth_mm.shape
    u, v = center if center is not None else (w // 2, h // 2)
    r = size // 2
    patch = depth_mm[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
    valid = patch[patch > 0].astype(np.float64)
    if valid.size == 0:
        return Measurement(0.0, 0.0, 0.0, 0)
    q1, med, q3 = np.percentile(valid, [25, 50, 75])
    return Measurement(float(med), valid.size / patch.size, float(q3 - q1), int(valid.size))


def clip_range(depth_mm, near=RANGE_MM[0], far=RANGE_MM[1]):
    """Alles außerhalb [near, far] wird 0 (= unbekannt)."""
    d = depth_mm.copy()
    d[(d < near) | (d > far)] = 0
    return d


def colorize(depth_mm, near=500, far=4500):
    """Tiefe -> BGR-Bild: rot/gelb = nah, blau = fern, schwarz = kein Wert."""
    import cv2
    d = depth_mm.astype(np.float32)
    x = np.clip((d - near) / (far - near), 0, 1)
    img = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_JET)
    img[d == 0] = 0
    return img
