"""Richtung einer Schallquelle: GCC-PHAT je Mikrofonpaar, SRP-PHAT über alle (Kapitel 12)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .array import MicArray


def gcc_phat(a, b, interp=16):
    n = len(a) + len(b)
    A = np.fft.rfft(a, n)
    B = np.fft.rfft(b, n)
    R = np.conj(A) * B
    R /= np.abs(R) + 1e-12                 # PHAT: nur die Phase zählt
    cc = np.fft.irfft(R, n * interp)       # 16-fach feiner als ein Abtastwert
    half = n * interp // 2
    return np.concatenate([cc[-half:], cc[:half + 1]])


def lag_samples(a, b, interp=16, max_lag=20.0) -> float:
    """Um wie viele Abtastwerte b später kommt als a (gebrochen)."""
    cc = gcc_phat(a, b, interp)
    mid = len(cc) // 2
    r = int(max_lag * interp)
    k = int(np.argmax(cc[mid - r: mid + r + 1]))
    return (k - r) / interp


class DoaEstimator:
    def __init__(self, array: MicArray = None, step_deg=1.0, interp=16):
        self.array = array or MicArray()
        self.interp = interp
        self.angles = np.arange(-90.0, 90.0 + 1e-9, step_deg)
        self._pair_shift: Dict[Tuple[int, int], np.ndarray] = {
            (i, j): self.array.pair_shift(i, j, self.angles) for (i, j) in self.array.pairs}

    def scores(self, block):
        score = np.zeros(len(self.angles))
        per_pair = {}
        for (i, j), shift in self._pair_shift.items():      # vorab: erwartete Verschiebung je Winkel
            cc = gcc_phat(block[:, i], block[:, j], self.interp)
            mid = len(cc) // 2
            idx = np.clip(np.round(mid + shift * self.interp).astype(int), 0, len(cc) - 1)
            per_pair[(i, j)] = cc[idx]
            score += cc[idx]
        return score, per_pair

    def estimate(self, block):
        score, _ = self.scores(block)
        k = int(np.argmax(score))
        q = float((score[k] - score.mean()) / (np.abs(score).max() + 1e-12))   # Güte
        return float(self.angles[k]), max(0.0, min(1.0, q))

    def pair_angles(self, block):
        _, per_pair = self.scores(block)
        return {p: float(self.angles[int(np.argmax(s))]) for p, s in per_pair.items()}
