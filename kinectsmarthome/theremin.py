"""Theremin aus der Luft: rechte Hand Tonhöhe, linke Hand Lautstärke (Kapitel 26)."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .gestures import body_frame
from .joints import J

SCALES = {"dur": (0, 2, 4, 5, 7, 9, 11), "pentatonik": (0, 2, 4, 7, 9),
          "chromatisch": tuple(range(12))}


def snap_to_scale(f, f_min, scale):
    """Frequenz auf den nächsten Ton einer Tonleiter über f_min ziehen."""
    steps = SCALES[scale] if isinstance(scale, str) else scale
    semis = 12 * math.log2(f / f_min)
    octave, rest = divmod(semis, 12)
    best = min(list(steps) + [12], key=lambda s: abs(s - rest))
    return f_min * 2 ** ((octave * 12 + best) / 12)


class Theremin:
    def __init__(self, f_min=220.0, oct_per_m=4.0, min_dist=0.05, max_dist=0.6,
                 vol_range=0.6, scale=None, offset=(0.45, 0.0, 0.30)):
        self.f_min, self.oct_per_m = f_min, oct_per_m
        self.min_dist, self.max_dist = min_dist, max_dist
        self.vol_range, self.scale, self.offset = vol_range, scale, np.array(offset)
        self.pitch_point: Optional[np.ndarray] = None

    def place_antenna(self, sk):
        """Antenne 45 cm rechts neben und 30 cm vor die rechte Schulter (Körperkoordinaten)."""
        _, right, up, fwd = body_frame(sk)
        o = sk[J.SHOULDER_RIGHT]
        self.pitch_point = o + self.offset[0] * right + self.offset[1] * up + self.offset[2] * fwd
        return self.pitch_point

    def pitch(self, hand: np.ndarray) -> float:
        d = float(np.clip(np.linalg.norm(hand - self.pitch_point), self.min_dist, self.max_dist))
        f = self.f_min * 2 ** ((self.max_dist - d) * self.oct_per_m)
        return snap_to_scale(f, self.f_min, self.scale) if self.scale else f

    def volume(self, hand: np.ndarray, hip_y: float) -> float:
        return float(np.clip((hand[1] - hip_y) / self.vol_range, 0.0, 1.0))

    def update(self, sk):
        return self.pitch(sk[J.HAND_RIGHT]), self.volume(sk[J.HAND_LEFT], sk[J.HIP_CENTER][1])


class Synth:
    """Phasenkontinuierlicher Ton mit weichem Gleiten (60 ms) zu Frequenz und Lautstärke."""

    def __init__(self, rate=48000, glide=0.06):
        self.rate, self.glide = rate, glide
        self.freq, self.vol = 220.0, 0.0
        self.target_freq, self.target_vol = 220.0, 0.0
        self._phase = 0.0

    def set_target(self, freq, vol):
        self.target_freq, self.target_vol = float(freq), float(vol)

    def render(self, n) -> np.ndarray:
        tf, tv = self.target_freq, self.target_vol
        a = 1 - math.exp(-1.0 / (self.glide * self.rate))      # Glättung je Sample
        k = np.arange(1, n + 1)
        decay = (1 - a) ** k
        f = tf + (self.freq - tf) * decay                       # exponentiell zum Ziel
        v = tv + (self.vol - tv) * decay
        phase = self._phase + 2 * np.pi * np.cumsum(f) / self.rate
        out = v * (0.8 * np.sin(phase) + 0.15 * np.sin(2 * phase) + 0.05 * np.sin(3 * phase))
        self._phase = float(phase[-1] % (2 * np.pi))
        self.freq, self.vol = float(f[-1]), float(v[-1])
        return (0.5 * out).astype(np.float32)
