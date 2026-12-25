"""Merkmale eines Skeletts und Haltung: steht, sitzt, hockt, liegt (Kapitel 10)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .events import Event
from .joints import J


def angle(a, b, c):
    """Winkel bei b (Grad) zwischen den Strecken b->a und b->c."""
    v1, v2 = a - b, c - b
    return np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))


def features(sk) -> Dict[str, float]:
    """Höhen in Metern über dem Boden, Winkel in Grad."""
    kl = angle(sk[J.HIP_LEFT], sk[J.KNEE_LEFT], sk[J.ANKLE_LEFT])
    kr = angle(sk[J.HIP_RIGHT], sk[J.KNEE_RIGHT], sk[J.ANKLE_RIGHT])    # 180° = gestreckt
    # Oberkörper: Wirbelsäule -> Schultermitte. Die Hüfte ist im Sitzen oft verdeckt.
    trunk = sk[J.SHOULDER_CENTER] - sk[J.SPINE]
    tilt = np.degrees(np.arccos(trunk[1] / np.linalg.norm(trunk)))      # 0° = aufrecht
    f = {
        "head_y": sk[J.HEAD][1],
        "hip_y": sk[J.HIP_CENTER][1],
        "knee_angle": min(kl, kr),
        "torso_tilt": tilt,
        "hand_r_y": sk[J.HAND_RIGHT][1],
        "hand_l_y": sk[J.HAND_LEFT][1],
    }
    return {k: round(float(v), 3) for k, v in f.items()}


def classify(f) -> str:
    if f["torso_tilt"] > 60 or f["head_y"] < 0.6:
        return "lying"
    if f["knee_angle"] < 120 and f["hip_y"] < 0.75:
        return "sitting" if f["torso_tilt"] < 20 else "squatting"
    if f["knee_angle"] > 150 and f["hip_y"] > 0.75:
        return "standing"
    return "unknown"


class PostureTracker:
    """Meldet eine Haltung erst, wenn sie 0,8 s stabil ist, und nur bei einem Wechsel."""

    def __init__(self, hold=0.8):
        self.hold = hold
        self._cand: Dict[int, tuple] = {}            # Person -> (Haltung, seit)
        self.current: Dict[int, str] = {}
        self.last_features: Dict[int, Dict[str, float]] = {}

    def update(self, skeletons, t) -> List[Event]:
        out = []
        for sk in skeletons:
            f = features(sk)
            self.last_features[sk.id] = f
            p = classify(f)
            cand, since = self._cand.get(sk.id, (None, t))
            if p != cand:
                self._cand[sk.id] = (p, t)
                continue
            if p != "unknown" and p != self.current.get(sk.id) and t - since >= self.hold - 1e-6:
                self.current[sk.id] = p
                out.append(Event("haltung", p, None, t, "posture", sk.id))
        return out
