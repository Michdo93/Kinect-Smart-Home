"""Lage der vier Mikrofone und erwartete Laufzeiten (Kapitel 12)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import RATE

SPEED_OF_SOUND = 343.0
DEFAULT_MIC_X = (-0.113, 0.036, 0.076, 0.113)    # Lage je ALSA-Kanal (m)


@dataclass
class MicArray:
    x: Sequence[float] = DEFAULT_MIC_X
    rate: int = RATE

    def delays(self, azimuth_deg):
        """Ankunftszeit je Mikrofon (s) relativ zur Mitte; wer näher ist, hört früher."""
        s = np.sin(np.radians(azimuth_deg))
        return -np.asarray(self.x) * s / SPEED_OF_SOUND

    def pair_shift(self, i, j, azimuth_deg):
        """Wie viele Abtastwerte j später hört als i (Vektor über Winkel)."""
        x = np.asarray(self.x)
        s = np.sin(np.radians(azimuth_deg))
        return (x[i] - x[j]) * s / SPEED_OF_SOUND * self.rate

    @property
    def pairs(self):
        n = len(self.x)
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
