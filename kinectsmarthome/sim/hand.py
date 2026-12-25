"""21 Handpunkte für den Simulator: offene Hand, Faust, 1–3 Finger, Pinch (Kapitel 10).

Punkte wie beim MediaPipe Hand Landmarker: 0 Handgelenk, 1–4 Daumen, 5–8 Zeige-,
9–12 Mittel-, 13–16 Ring-, 17–20 kleiner Finger. Der Simulator rendert die Finger nicht
genau; die Punkte sind die Wahrheit, aus der der SimHandEstimator schätzt.
"""

from __future__ import annotations

import numpy as np

U = 0.045                       # Längeneinheit der Vorlage (m)
# Grundgelenke (quer, längs) in Einheiten; quer > 0 = Daumenseite
BASE = {"index": (0.6, 1.7), "middle": (0.2, 1.7), "ring": (-0.2, 1.7), "pinky": (-0.6, 1.7)}
SEGMENTS = {"index": (0.8, 0.5, 0.4), "middle": (0.88, 0.55, 0.44),
            "ring": (0.8, 0.5, 0.4), "pinky": (0.64, 0.4, 0.32)}
FINGERS = ("index", "middle", "ring", "pinky")
CURL = np.radians([80, 100, 60])              # Faust: Grund-, Mittel-, Endgelenk
PINCH_CURL = np.radians([38, 48, 28])

POSES = {   # gestreckt? Daumen, Zeige, Mittel, Ring, Klein
    "offen": (1, 1, 1, 1, 1), "faust": (0, 0, 0, 0, 0), "eins": (0, 1, 0, 0, 0),
    "zwei": (0, 1, 1, 0, 0), "drei": (0, 1, 1, 1, 0), "pinch": ("p", "p", 1, 1, 1),
}


def _finger(base, segs, curl):
    """Punkte eines Fingers in der Handebene (quer, längs, vorn) mit Beugung zur Handfläche."""
    pts = [np.array([base[0], base[1], 0.0])]
    ang = 0.0
    for L, c in zip(segs, curl):
        ang += c
        pts.append(pts[-1] + L * np.array([0.0, np.cos(ang), np.sin(ang)]))
    return pts


def local_landmarks(state):
    """state: dict Finger -> Beugung 0 (gestreckt) … 1 (Faust), 'pinch' 0 … 1."""
    P = np.zeros((21, 3))
    pinch = state.get("pinch", 0.0)
    for k, f in enumerate(FINGERS):
        curl = CURL * state[f]
        if f == "index" and pinch > 0:
            curl = (1 - pinch) * curl + pinch * PINCH_CURL
        pts = _finger(BASE[f], SEGMENTS[f], curl)
        P[5 + 4 * k: 9 + 4 * k] = pts
    # Daumen: gestreckt seitlich nach oben, gebeugt über die Finger, beim Pinch zur Zeigespitze
    ext = np.array([[0.5, 0.5, 0.0], [0.95, 1.0, 0.05], [1.4, 1.5, 0.08], [1.75, 1.88, 0.1]])
    fold = np.array([[0.5, 0.5, 0.05], [0.9, 1.0, 0.25], [0.75, 1.4, 0.55], [0.45, 1.35, 0.62]])
    th = state["thumb"]
    T = (1 - th) * ext + th * fold
    if pinch > 0:
        tip = P[8] + np.array([0.05, -0.05, 0.12])
        pin = np.array([T[0], T[1], 0.5 * (T[1] + tip) + np.array([0.15, 0, 0.1]), tip])
        T = (1 - pinch) * T + pinch * pin
    P[1:5] = T
    return P * U


def pose_state(name):
    spec = POSES[name]
    st = {"thumb": 0.0 if spec[0] == 1 else 1.0, "pinch": 0.0}
    for f, s in zip(FINGERS, spec[1:]):
        st[f] = 0.0 if s == 1 else 1.0
    if spec[1] == "p":
        st.update(thumb=0.0, index=0.0, pinch=1.0)
    return st


def blend(a, b, w):
    return {k: (1 - w) * a[k] + w * b[k] for k in a}


def world_landmarks(local, palm_center, across, up, normal):
    """Vorlage -> Raum; die Handflächenmitte (0, 5, 9, 13, 17) liegt auf palm_center."""
    M = np.stack([across, up, normal], axis=1)
    pts = local @ M.T
    return pts - pts[[0, 5, 9, 13, 17]].mean(axis=0) + palm_center
