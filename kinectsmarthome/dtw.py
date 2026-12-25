"""Eigene Gesten mit Dynamic Time Warping: aufnehmen, speichern, erkennen (Kapitel 10)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .events import Event
from .gestures import HANDS, to_body

TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "data" / "gesten"


def dtw_distance(a, b):
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)    # (n, m) alle Paare
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for k in range(2, n + m + 1):                  # Gegendiagonale i + j = k
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        acc[i, j] = cost[i - 1, j - 1] + np.minimum(np.minimum(acc[i - 1, j], acc[i, j - 1]),
                                                   acc[i - 1, j - 1])
    return float(acc[n, m] / (n + m))


def dtw_distance_loops(a, b):
    """Dasselbe mit zwei Schleifen – langsam, nur für die Tests."""
    n, m = len(a), len(b)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            acc[i, j] = c + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / (n + m))


class MovementSegmenter:
    """Schneidet Bewegungen aus: Beginn, wenn die Hand über Brusthöhe oder deutlich vor dem
    Körper ist; Ende, wenn sie wieder sinkt."""

    def __init__(self, hand="right", up_start=-0.20, fwd_start=0.30, min_len=0.5, max_len=4.0,
                 min_move=0.10):
        self.hand, self.up_start, self.fwd_start = hand, up_start, fwd_start
        self.min_move = min_move
        self.min_len, self.max_len = min_len, max_len
        self._buf: List[Tuple[float, np.ndarray]] = []
        self.active = False

    def update(self, sk, t) -> Optional[Tuple[float, float, np.ndarray]]:
        """Liefert (Beginn, Ende, Merkmale (n, 3)) am Ende einer Bewegung."""
        p = to_body(sk, sk[HANDS[self.hand]])
        raised = p[1] > self.up_start or p[2] > self.fwd_start
        if raised:
            if not self.active:
                self.active, self._buf = True, []
            self._buf.append((t, p))
            if t - self._buf[0][0] > self.max_len:
                self.active, self._buf = False, []
            return None
        if self.active:
            self.active = False
            buf, self._buf = self._buf, []
            if buf and buf[-1][0] - buf[0][0] >= self.min_len:
                P = np.array([q for _, q in buf])
                if np.ptp(P, axis=0).max() >= self.min_move:   # Stillstand ist keine Geste
                    return buf[0][0], buf[-1][0], P - P[0]      # relativ zum Anfang
        return None


def save_template(name, feats, directory=TEMPLATE_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    n = len(list(directory.glob(f"{name}_*.npy"))) + 1
    path = directory / f"{name}_{n:02d}.npy"
    np.save(path, feats.astype(np.float32))
    return path


def load_templates(directory=TEMPLATE_DIR, names=None) -> Dict[str, List[np.ndarray]]:
    out: Dict[str, List[np.ndarray]] = {}
    for p in sorted(Path(directory).glob("*_*.npy")):
        name = p.stem.rsplit("_", 1)[0]
        if names is None or name in names:
            out.setdefault(name, []).append(np.load(p))
    return out


class DtwRecognizer:
    def __init__(self, templates, threshold=0.08, hand="right"):
        self.templates = templates
        self.threshold = threshold
        self.segmenters: Dict[int, MovementSegmenter] = {}
        self.hand = hand

    def classify(self, feats) -> Tuple[Optional[str], float]:
        best, best_d = None, np.inf
        for name, temps in self.templates.items():
            for tpl in temps:
                d = dtw_distance(feats, tpl)
                if d < best_d:
                    best, best_d = name, d
        return best, best_d

    def update(self, skeletons, t) -> List[Event]:
        out = []
        for sk in skeletons:
            seg = self.segmenters.setdefault(sk.id, MovementSegmenter(self.hand))
            r = seg.update(sk, t)
            if r is None:
                continue
            t0, t1, feats = r
            name, d = self.classify(feats)
            extra = {"dauer": round(t1 - t0, 2), "best": name}
            if d <= self.threshold:                 # eigene Geste: "winken:erkannt"
                out.append(Event(name, "erkannt", round(d, 3), t, "dtw", sk.id, extra))
            else:
                out.append(Event("bewegung", "unbekannt", round(d, 3), t, "dtw", sk.id, extra))
        return out
