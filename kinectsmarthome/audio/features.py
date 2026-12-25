"""Pegel in dBFS und ein einfacher Hochpass (Kapitel 11)."""

from __future__ import annotations

import numpy as np


def level_dbfs(x) -> float:
    """Effektivwert in dB bezogen auf die Vollaussteuerung (−1 … 1)."""
    x = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(x * x)) if x.size else 0.0
    return float(20 * np.log10(max(rms, 1e-10)))


def channel_levels(block):
    return [level_dbfs(block[:, c]) for c in range(block.shape[1])]


class Highpass:
    """Butterworth 2. Ordnung als Biquad (Zustand bleibt zwischen Blöcken erhalten)."""

    def __init__(self, cutoff=1000.0, rate=16000):
        w0 = 2 * np.pi * cutoff / rate
        alpha = np.sin(w0) / np.sqrt(2)
        c = np.cos(w0)
        b = np.array([(1 + c) / 2, -(1 + c), (1 + c) / 2])
        a = np.array([1 + alpha, -2 * c, 1 - alpha])
        self.b, self.a = b / a[0], a / a[0]
        self.z = np.zeros(2)

    def __call__(self, x):
        b, a = self.b, self.a
        y = np.empty(len(x))
        z1, z2 = self.z
        for n, xn in enumerate(x):              # kurz genug: 128 Werte je Rahmen
            yn = b[0] * xn + z1
            z1 = b[1] * xn - a[1] * yn + z2
            z2 = b[2] * xn - a[2] * yn
            y[n] = yn
        self.z = np.array([z1, z2])
        return y


def bar(db, lo=-80.0, hi=0.0, n=12):
    k = int(round(np.clip((db - lo) / (hi - lo), 0, 1) * n))
    return "#" * k + "." * (n - k)
