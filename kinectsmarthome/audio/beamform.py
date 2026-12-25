"""Beamforming: in eine Richtung hinhören (Delay-and-Sum, Kapitel 12)."""

from __future__ import annotations

import numpy as np

from .array import MicArray


def frac_shift(x, samples):
    """Signal um (auch gebrochene) Samples verschieben – exakt über die Phase im Spektrum."""
    n = len(x)
    X = np.fft.rfft(x, 2 * n)
    f = np.fft.rfftfreq(2 * n)
    return np.fft.irfft(X * np.exp(-2j * np.pi * f * samples), 2 * n)[:n]


def delay_and_sum(block, azimuth_deg, array=MicArray()):
    d = array.delays(azimuth_deg) * array.rate         # Ankunft je Mikrofon (Samples)
    out = np.zeros(len(block))
    for ch in range(block.shape[1]):
        out += frac_shift(block[:, ch], -d[ch])        # spätere Ankunft nach vorn holen
    return out / block.shape[1]
