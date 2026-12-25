"""Datenklassen für das, was eine Quelle liefert (Kapitel 2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class DepthFrame:
    data: np.ndarray            # uint16, 480 x 640, Millimeter (0 = kein Wert)
    t: float                    # Zeit in Sekunden (Simulator: Szenenzeit)
    seq: int
    registered: bool = True     # Tiefe liegt pixelgenau auf dem Farbbild


@dataclass
class VideoFrame:
    data: np.ndarray            # uint8, 480 x 640 x 3 (RGB) oder 480 x 640 (IR)
    t: float
    seq: int
    kind: str = "rgb"           # "rgb" | "ir"


@dataclass
class MotionFrame:
    accel: np.ndarray           # m/s², Kamerakoordinaten (x rechts, y unten, z vorn)
    tilt_deg: float             # Motorwinkel, wie ihn die Kinect meldet
    t: float = 0.0
    led: str = ""


@dataclass
class AudioBlock:
    data: np.ndarray            # float32, (n, 4), −1 … 1
    t: float                    # Zeit des ersten Abtastwerts
    rate: int = 16000


@dataclass
class Bundle:
    """Ein Tiefenbild mit dem zuletzt gelieferten Farbbild und Bewegungszustand."""
    depth: DepthFrame
    video: Optional[VideoFrame] = None
    motion: Optional[MotionFrame] = None
    truth: Dict[str, Any] = field(default_factory=dict)   # nur im Simulator

    @property
    def t(self) -> float:
        return self.depth.t
