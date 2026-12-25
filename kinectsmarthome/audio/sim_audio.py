"""Ton im Simulator: jedes Geräusch an einem Ort im Raum (Kapitel 11).

Für jedes Mikrofon: Weg ausrechnen, Signal um die Laufzeit verschieben (auch um Bruchteile
eines Abtastwerts), mit der Entfernung abschwächen, zwei frühe Reflexionen (Boden, nächste
Wand) und Rauschen dazu.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import RATE
from .array import DEFAULT_MIC_X, SPEED_OF_SOUND

NOISE_DBFS = -62.0


def _env(n, attack, decay):
    t = np.arange(n) / RATE
    return np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-t / decay)


def synth(kind, dauer, text, rng) -> np.ndarray:
    """Signal am Ort der Quelle (Pegel etwa bei 1 m Abstand)."""
    if kind == "klatschen":
        n = int(0.06 * RATE)
        x = rng.normal(0, 1, n) * _env(n, 0.0005, 0.006)
        x = np.diff(np.concatenate([[0], x]))             # hell: Höhen betont
        return 0.25 * x / np.abs(x).max()
    if kind == "klopfen":
        n = int(0.12 * RATE)
        t = np.arange(n) / RATE
        x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * a
                for f, a in ((140, 1.0), (230, 0.6), (380, 0.3)))
        x = x * _env(n, 0.001, 0.018) + 0.5 * rng.normal(0, 1, n) * _env(n, 0.0005, 0.002)
        return 0.6 * x / np.abs(x).max()               # dumpf: Höhen nur im Anschlag
    if kind == "sprache":
        n = int(dauer * RATE)
        t = np.arange(n) / RATE
        f0 = 130 + 25 * np.sin(2 * np.pi * 1.3 * t) + 10 * rng.normal(0, 0.1, n).cumsum() / n
        ph = 2 * np.pi * np.cumsum(f0) / RATE
        x = np.zeros(n)
        for k in range(1, 30):                              # Obertöne mit Formanten
            f = k * 140
            g = sum(np.exp(-((f - F) / bw) ** 2) for F, bw in ((600, 200), (1200, 300), (2500, 400)))
            x += (0.3 + g) / k * np.sin(k * ph)
        syl = 0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t - np.pi / 2)   # Silben
        edge = np.minimum(1, np.minimum(t, dauer - t) / 0.05)
        x = x * syl * np.clip(edge, 0, 1) + 0.05 * rng.normal(0, 1, n) * syl
        return 0.05 * x / (np.sqrt(np.mean(x * x)) + 1e-9)
    if kind in ("fernseher", "musik"):
        n = int(dauer * RATE)
        t = np.arange(n) / RATE
        x = rng.normal(0, 1, n)
        # rosa-ähnlich: geglättetes Rauschen (Bässe stärker), dazu Stimmen-Brummen
        k = np.ones(4) / 4
        x = np.convolve(x, k, mode="same") + 0.5 * x
        x += 0.8 * np.sin(2 * np.pi * 110 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t))
        x *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.25 * t) ** 2
        return 0.005 * x / (np.sqrt(np.mean(x * x)) + 1e-9)
    if kind == "ton":
        n = int(dauer * RATE)
        t = np.arange(n) / RATE
        return 0.05 * np.sin(2 * np.pi * 440 * t)
    raise ValueError(f"unbekanntes Geräusch {kind!r}")


def frac_delay(x, samples, n_out):
    """x um (gebrochene) Abtastwerte verzögern, Länge n_out (über die Phase im Spektrum)."""
    m = 1 << int(np.ceil(np.log2(max(len(x) + abs(samples), n_out) + 64)))
    X = np.fft.rfft(x, m)
    f = np.fft.rfftfreq(m)
    y = np.fft.irfft(X * np.exp(-2j * np.pi * f * samples), m)
    return y[:n_out]


def render_scene_audio(scene, seed=3) -> np.ndarray:
    """Ganze Szene -> (n, 4) float32 im Bereich −1 … 1."""
    rng = np.random.default_rng(seed)
    n = int(scene.duration * RATE) + RATE // 2
    out = np.zeros((n, 4))
    mics = np.array([[x, scene.cam_height - 0.03, 0.02] for x in DEFAULT_MIC_X])
    room = scene.room
    for s in scene.sounds:
        sig = synth(s.kind, s.dauer, s.text, rng) * s.gain
        src = np.array(s.pos)
        start = int(round(s.t * RATE))
        # Spiegelquellen: Boden und die nächste Seitenwand
        walls = [(abs(src[0] - room["links"]), np.array([2 * room["links"] - src[0], src[1], src[2]])),
                 (abs(room["rechts"] - src[0]), np.array([2 * room["rechts"] - src[0], src[1], src[2]]))]
        images = [(src, 1.0), (np.array([src[0], -src[1], src[2]]), 0.4),
                  (min(walls, key=lambda w: w[0])[1], 0.3)]
        for m in range(4):
            acc = np.zeros(len(sig) + RATE // 4)
            for pos, g in images:
                d = float(np.linalg.norm(pos - mics[m]))
                acc += g / max(d, 0.3) * frac_delay(sig, d / SPEED_OF_SOUND * RATE, len(acc))
            end = min(n, start + len(acc))
            out[start:end, m] += acc[: end - start]
    noise = 10 ** (NOISE_DBFS / 20)
    out += rng.normal(0, noise, out.shape)
    return np.clip(out, -1, 1).astype(np.float32)


def speech_script(scene) -> List[Dict]:
    """Welcher Satz wann endet – für den ScriptedRecognizer."""
    return [{"t_end": s.t + s.dauer, "text": s.text, "azimuth": s.azimuth_deg}
            for s in scene.sounds if s.kind == "sprache" and s.text]
