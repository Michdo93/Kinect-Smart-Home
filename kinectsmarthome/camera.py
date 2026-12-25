"""Lochkamera-Modell der Kinect v1 (Kapitel 6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Intrinsics:
    fx: float = 525.0
    fy: float = 525.0
    cx: float = 319.5
    cy: float = 239.5
    width: int = 640
    height: int = 480

    def backproject(self, u, v, z):
        """Pixel + Tiefe (m) -> Punkt (m) im Kamerakoordinatensystem."""
        return np.array([(u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z])

    def project(self, p):
        """Punkt (m) -> Pixel. z muss > 0 sein."""
        x, y, z = p
        return self.fx * x / z + self.cx, self.fy * y / z + self.cy

    def rays(self):
        """Richtungsfaktoren je Pixel: x = rx · z, y = ry · z (einmal berechnet, gecacht)."""
        key = (self.fx, self.fy, self.cx, self.cy, self.width, self.height)
        if getattr(self, "_rays_key", None) != key:
            u = np.arange(self.width, dtype=np.float32)
            v = np.arange(self.height, dtype=np.float32)
            uu, vv = np.meshgrid(u, v)
            self._rays = ((uu - self.cx) / self.fx, (vv - self.cy) / self.fy)
            self._rays_key = key
        return self._rays

    def point_cloud(self, depth_mm, step=1):
        """Tiefenbild (mm) -> (N, 3)-Array in Metern, nur gültige Pixel (> 0)."""
        rx, ry = self.rays()
        d = depth_mm[::step, ::step].astype(np.float32) / 1000.0
        rx, ry = rx[::step, ::step], ry[::step, ::step]
        m = d > 0
        z = d[m]
        return np.stack([rx[m] * z, ry[m] * z, z], axis=1)

    def fov_deg(self):
        """Öffnungswinkel (horizontal, vertikal) in Grad."""
        return (float(np.degrees(2 * np.arctan(self.width / 2 / self.fx))),
                float(np.degrees(2 * np.arctan(self.height / 2 / self.fy))))


KINECT_V1 = Intrinsics()
