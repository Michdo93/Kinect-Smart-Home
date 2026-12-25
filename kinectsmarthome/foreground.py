"""Vordergrund: Hintergrund lernen, Maske, Blobs, nächster Punkt (Kapitel 8)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .camera import KINECT_V1, Intrinsics
from .geometry import RoomTransform


class Background:
    """Median vieler Tiefenbilder des leeren Raums; 0 = nie gültig gewesen."""

    def __init__(self, data: Optional[np.ndarray] = None):
        self.data = data

    @classmethod
    def learn(cls, frames) -> "Background":
        stack = np.stack([f.astype(np.float32) for f in frames])
        stack[stack == 0] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(stack, axis=0)
        return cls(np.nan_to_num(med, nan=0.0).round().astype(np.uint16))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.data)

    @classmethod
    def load(cls, path) -> "Background":
        return cls(np.load(path))

    def mask(self, depth_mm, min_diff_mm=60.0, rel=0.03):
        d = depth_mm.astype(np.float32)
        bg = self.data.astype(np.float32)
        valid = d > 0
        tol = min_diff_mm + rel * bg
        fg = valid & (bg > 0) & (d < bg - tol)
        fg |= valid & (bg == 0) & (d < 4000)      # Hintergrund unbekannt: alles unter 4 m
        return fg


def clean_mask(mask, open_px=3, close_px=7):
    """Öffnen (einzelne Pixel weg), dann Schließen (kleine Lücken zu)."""
    m = mask.astype(np.uint8)
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k2)
    return m.astype(bool)


@dataclass
class Blob:
    label: int
    pixels: int
    bbox: tuple                 # u, v, Breite, Höhe in Pixeln
    distance_m: float           # Median der Kameraentfernung
    size: np.ndarray            # Breite (X), Höhe (Y), Tiefe (Z) in m
    top: float                  # Oberkante über dem Boden (m)
    foot: tuple                 # (x, z) Fußpunkt auf dem Boden
    centroid_px: tuple

    @property
    def is_person(self) -> bool:
        return self.top > 1.0


def find_blobs(mask, depth_mm, room: RoomTransform, intr: Intrinsics = KINECT_V1,
               min_pixels=1500, step=2) -> List[Blob]:
    """Zusammenhängende Flächen der Maske -> vermessene Blobs, größte zuerst."""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    rx, ry = intr.rays()
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_pixels:
            continue
        sel = (labels == i) & (depth_mm > 0)
        vv, uu = np.nonzero(sel)
        vv, uu = vv[::step], uu[::step]
        z = depth_mm[vv, uu].astype(np.float64) / 1000.0
        pc = np.stack([rx[vv, uu] * z, ry[vv, uu] * z, z], axis=1)
        pr = room.to_room(pc)
        lo = np.percentile(pr, 2, axis=0)
        hi = np.percentile(pr, 98, axis=0)
        x, y, w, h = (int(v) for v in stats[i, :4])
        out.append(Blob(i, area, (x, y, w, h), float(np.median(z)), hi - lo, float(hi[1]),
                        (float(np.median(pr[:, 0])), float(np.median(pr[:, 2]))),
                        (float(cents[i][0]), float(cents[i][1]))))
    out.sort(key=lambda b: -b.pixels)
    return out


def nearest_blob_point(mask, depth_mm, radius_px=40):
    """Nächster Punkt der Maske und Mittel der Pixel bis 12 cm dahinter (die Hand).

    Liefert (u, v, Tiefe in mm, Anzahl Pixel) oder None."""
    if not mask.any():
        return None
    d = np.where(mask & (depth_mm > 0), depth_mm, 65535).astype(np.int32)
    v, u = np.unravel_index(int(np.argmin(d)), d.shape)
    zmin = d[v, u]
    if zmin == 65535:
        return None
    v0, u0 = max(0, v - radius_px), max(0, u - radius_px)
    region = d[v0:v + radius_px + 1, u0:u + radius_px + 1]
    sel = region < zmin + 120              # 12 cm hinter der Spitze: die Hand
    vv, uu = np.nonzero(sel)
    return int(u0 + uu.mean()), int(v0 + vv.mean()), float(region[sel].mean()), int(sel.sum())


def overlay(bgr, mask, blobs=(), color=(255, 255, 255)):
    """Maske aufhellen und Blobs mit Oberkante beschriften."""
    out = bgr.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array(color)).astype(np.uint8)
    for b in blobs:
        x, y, w, h = b.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255) if b.is_person else
                      (255, 200, 0), 2)
        cv2.putText(out, f"{b.top:.2f} m", (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
