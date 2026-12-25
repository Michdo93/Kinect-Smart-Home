"""Personen im Simulator: Drehbuch, Haltung, Gesten-Makros -> 20 Gelenke (Kapitel 2).

Raumkoordinaten: x nach rechts aus Sicht der Kinect, y nach oben, z nach vorn (weg von der
Kinect), Ursprung auf dem Boden unter der Kinect. yaw = 0: die Person schaut zur Kinect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from ..joints import J, N_JOINTS

UP = np.array([0.0, 1.0, 0.0])

# Gelenke im Körpersystem (rechts, Höhe über Boden, vorn) für 1,75 m Körpergröße
STAND = {
    J.HIP_CENTER: (0.0, 0.93, 0.0), J.SPINE: (0.0, 1.15, -0.01),
    J.SHOULDER_CENTER: (0.0, 1.45, 0.0), J.HEAD: (0.0, 1.63, 0.02),
    J.SHOULDER_LEFT: (-0.18, 1.42, 0.0), J.SHOULDER_RIGHT: (0.18, 1.42, 0.0),
    J.HIP_LEFT: (-0.10, 0.90, 0.0), J.HIP_RIGHT: (0.10, 0.90, 0.0),
    J.KNEE_LEFT: (-0.10, 0.50, 0.01), J.KNEE_RIGHT: (0.10, 0.50, 0.01),
    J.ANKLE_LEFT: (-0.10, 0.08, -0.02), J.ANKLE_RIGHT: (0.10, 0.08, -0.02),
    J.FOOT_LEFT: (-0.10, 0.04, 0.08), J.FOOT_RIGHT: (0.10, 0.04, 0.08),
}
SIT = {
    J.HIP_CENTER: (0.0, 0.55, -0.05), J.SPINE: (0.0, 0.78, -0.07),
    J.SHOULDER_CENTER: (0.0, 1.07, -0.06), J.HEAD: (0.0, 1.22, -0.04),
    J.SHOULDER_LEFT: (-0.18, 1.04, -0.06), J.SHOULDER_RIGHT: (0.18, 1.04, -0.06),
    J.HIP_LEFT: (-0.10, 0.53, -0.05), J.HIP_RIGHT: (0.10, 0.53, -0.05),
    J.KNEE_LEFT: (-0.12, 0.52, 0.40), J.KNEE_RIGHT: (0.12, 0.52, 0.40),
    J.ANKLE_LEFT: (-0.12, 0.08, 0.44), J.ANKLE_RIGHT: (0.12, 0.08, 0.44),
    J.FOOT_LEFT: (-0.12, 0.04, 0.54), J.FOOT_RIGHT: (0.12, 0.04, 0.54),
}
REST_HAND = {"stand": (0.21, -0.65, 0.03), "sit": (0.16, -0.50, 0.30)}   # rel. Schultermitte
UPPER_ARM, FOREARM, HAND_LEN = 0.28, 0.26, 0.07


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def body_axes(yaw_deg):
    y = np.radians(yaw_deg)
    fwd = np.array([-np.sin(y), 0.0, -np.cos(y)])
    right = np.cross(UP, fwd)
    return right, fwd


# --- Gesten-Makros -----------------------------------------------------------------------
# Ziele der rechten Hand relativ zur Schultermitte (rechts, oben, vorn); None = Ruhehaltung.

def _path(keys, p):
    """Stückweise Interpolation zwischen (Phase, Ziel)-Paaren."""
    for (p0, a), (p1, b) in zip(keys, keys[1:]):
        if p0 <= p <= p1:
            w = smooth((p - p0) / max(1e-9, p1 - p0))
            return a, b, w
    return keys[-1][1], keys[-1][1], 1.0


def gesture_target(name, p, dur, params):
    """-> (Ziel rechte Hand, Ziel linke Hand, Beugung der Knie 0…1); Ziele None = Ruhe."""
    N = None
    if name == "hand_hoch":
        T = (0.22, 0.52, 0.10)
        return _path([(0, N), (0.15, T), (0.85, T), (1, N)], p), None, 0.0
    if name in ("wischen_aussen", "wischen_innen"):
        A, B = (-0.05, -0.05, 0.36), (0.53, -0.05, 0.30)
        if name == "wischen_innen":
            A, B = (0.45, -0.05, 0.30), (-0.13, -0.05, 0.36)
        return _path([(0, N), (0.22, A), (0.30, A), (0.62, B), (0.72, B), (1, N)], p), None, 0.0
    if name == "druecken":
        A, B = (0.15, -0.08, 0.15), (0.15, -0.08, 0.55)
        return _path([(0, N), (0.25, A), (0.45, A), (0.62, B), (0.80, B), (1, N)], p), None, 0.0
    if name == "kreis":
        c, r = np.array([0.18, -0.02, 0.40]), 0.17
        richtung = -1.0 if params.get("richtung", "cw") == "cw" else 1.0
        if 0.15 <= p <= 0.85:
            a = np.pi / 2 + richtung * 2 * np.pi * 1.0 * (p - 0.15) / 0.70
            pt = tuple(c + r * np.array([np.cos(a), np.sin(a), 0.0]))
            return (pt, pt, 1.0), None, 0.0
        start = tuple(c + r * np.array([0.0, 1.0, 0.0]))
        return _path([(0, N), (0.15, start), (0.85, start), (1, N)], p), None, 0.0
    if name == "winken":
        base = np.array([0.30, 0.18, 0.12])
        if 0.15 <= p <= 0.85:
            off = 0.13 * np.sin(2 * np.pi * 2.2 * (p - 0.15) * dur)
            pt = tuple(base + np.array([off, 0.0, 0.0]))
            return (pt, pt, 1.0), None, 0.0
        return _path([(0, N), (0.15, tuple(base)), (0.85, tuple(base)), (1, N)], p), None, 0.0
    if name == "dimmen":
        ziel = float(params.get("ziel", 50))
        top = (0.22, 0.42, 0.12)
        lvl = (0.22, -0.52 + 0.70 * ziel / 100.0, 0.12)    # Hüfte 0 %, Kopf 100 %
        return _path([(0, N), (0.15, top), (0.40, top), (0.70, lvl), (0.90, lvl), (1, N)],
                     p), None, 0.0
    if name == "kniebeugen":
        n = int(params.get("anzahl", 5))
        arms = (0.18, -0.02, 0.45)
        phase = (p * n) % 1.0
        bend = 0.5 - 0.5 * np.cos(2 * np.pi * phase) if 0 < p < 1 else 0.0
        hand = _path([(0, N), (0.05, arms), (0.95, arms), (1, N)], p)
        return hand, hand, bend * float(params.get("tiefe", 1.0))
    if name == "hand_zeigen":               # Hand neben die Schulter heben und halten
        T = (0.30, 0.02, 0.12)
        r = min(0.3, 0.6 / dur)
        return _path([(0, N), (r, T), (1 - r, T), (1, N)], p), None, 0.0
    if name == "wischen_raum":              # Hand im Raum von „von“ nach „bis“ ziehen (Regler)
        a, b = np.array(params["von"], float), np.array(params["bis"], float)
        r = min(0.25, 0.35 / dur)
        q = min(1.0, max(0.0, (p - r) / max(1e-6, 1 - 2 * r)))
        w = smooth(min(p, 1 - p) / r)
        return ("raum", tuple(a + smooth(q) * (b - a)), w), None, 0.0
    if name == "hand_weg":                  # Hand über Wegpunkte im Raum führen (Theremin)
        pts = [(float(q[0]), np.array(q[1:4], float)) for q in params["punkte"]]
        tt = p * dur
        pos = pts[-1][1]
        for (ta, a), (tb, b) in zip(pts, pts[1:]):
            if ta <= tt <= tb:
                pos = a + smooth((tt - ta) / max(1e-6, tb - ta)) * (b - a)
                break
        else:
            if tt < pts[0][0]:
                pos = pts[0][1]
        r = min(0.3, 0.6 / dur)
        w = smooth(min(p, 1 - p) / r)
        return ("raum", tuple(pos), w), None, 0.0
    if name == "hand_an":                   # Hand an einen Punkt im Raum (Hotspot) halten
        r = min(0.3, 0.35 / dur)
        w = smooth(min(p, 1 - p) / r)
        return ("raum", tuple(params["ziel"]), w), None, 0.0
    return None, None, 0.0


# --- Personen ----------------------------------------------------------------------------

@dataclass
class Gesture:
    name: str
    t0: float
    dur: float
    params: Dict = field(default_factory=dict)
    hand: str = "right"


@dataclass
class Person:
    name: str
    keys: List[Dict]
    size: float = 1.75
    shirt: tuple = (60, 90, 150)
    trousers: tuple = (50, 50, 60)
    skin: tuple = (222, 184, 150)
    pos_keys: List = field(default_factory=list)
    gestures: List[Gesture] = field(default_factory=list)
    postures: List = field(default_factory=list)      # (t, "sit"|"stand")
    fingers: List = field(default_factory=list)       # (t, "offen"|"faust"|…)
    present: tuple = (0.0, 1e9)

    @classmethod
    def from_dict(cls, d):
        p = cls(d.get("name", "person"), d.get("keys", []), float(d.get("groesse", 1.75)))
        if "farbe" in d:
            p.shirt = tuple(d["farbe"])
        p.present = (float(d.get("ab", 0.0)), float(d.get("bis", 1e9)))
        for k in p.keys:
            t = float(k.get("t", 0.0))
            if "x" in k or "z" in k:
                p.pos_keys.append((t, float(k.get("x", 0)), float(k.get("z", 2)),
                                   float(k.get("yaw", 0))))
            if "geste" in k:
                params = {a: b for a, b in k.items()
                          if a not in ("t", "geste", "dauer", "hand", "finger")}
                p.gestures.append(Gesture(k["geste"], t, float(k.get("dauer", 1.5)), params,
                                          k.get("hand", "right")))
            if "haltung" in k:
                p.postures.append((t, k["haltung"]))
            if "finger" in k:
                p.fingers.append((t, k["finger"]))
        if not p.pos_keys:
            p.pos_keys.append((0.0, 0.0, 2.5, 0.0))
        return p

    def visible(self, t):
        return self.present[0] <= t <= self.present[1]

    def placement(self, t):
        """(x, z, yaw, Geschwindigkeit) zum Zeitpunkt t."""
        ks = self.pos_keys
        if t <= ks[0][0]:
            return ks[0][1], ks[0][2], ks[0][3], 0.0
        for a, b in zip(ks, ks[1:]):
            if a[0] <= t <= b[0]:
                w = (t - a[0]) / max(1e-9, b[0] - a[0])
                dyaw = (b[3] - a[3] + 180) % 360 - 180
                speed = np.hypot(b[1] - a[1], b[2] - a[2]) / max(1e-9, b[0] - a[0])
                return (a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]),
                        a[3] + w * dyaw, speed)
        return ks[-1][1], ks[-1][2], ks[-1][3], 0.0

    def sit_amount(self, t):
        s = 0.0
        for tk, h in sorted(self.postures):
            if t >= tk:
                target = 1.0 if h in ("sit", "sitzen") else 0.0
                s = s + (target - s) * smooth((t - tk) / 1.0)
        return s

    def joints(self, t) -> np.ndarray:
        """(20, 3) Gelenkpositionen im Raum."""
        x, z, yaw, speed = self.placement(t)
        right, fwd = body_axes(yaw)
        sc = self.size / 1.75
        sit = self.sit_amount(t)
        bend = 0.0
        hand_r = hand_l = None
        for g in self.gestures:
            if g.t0 <= t <= g.t0 + g.dur:
                tr, tl, b = gesture_target(g.name, (t - g.t0) / g.dur, g.dur, g.params)
                if g.hand == "left":
                    tr, tl = tl, tr
                hand_r = tr if tr is not None else hand_r
                hand_l = tl if tl is not None else hand_l
                bend = max(bend, b)
        loc = {}
        for j in STAND:
            a, b = np.array(STAND[j]), np.array(SIT[j])
            loc[j] = (1 - sit) * a + sit * b
        if bend > 0:                                    # Kniebeuge: Hüfte runter und zurück
            drop = 0.38 * bend
            for j in (J.HIP_CENTER, J.SPINE, J.SHOULDER_CENTER, J.HEAD, J.SHOULDER_LEFT,
                      J.SHOULDER_RIGHT, J.HIP_LEFT, J.HIP_RIGHT):
                loc[j] = loc[j] + np.array([0.0, -drop, -0.18 * bend])
            for j in (J.KNEE_LEFT, J.KNEE_RIGHT):
                loc[j] = loc[j] + np.array([0.0, -0.10 * bend, 0.20 * bend])
        if speed > 0.1 and sit < 0.5:                   # Gehen: Beine schwingen
            ph = np.sin(2 * np.pi * 1.8 * t)
            for j, s in ((J.KNEE_LEFT, 1), (J.ANKLE_LEFT, 1), (J.FOOT_LEFT, 1),
                         (J.KNEE_RIGHT, -1), (J.ANKLE_RIGHT, -1), (J.FOOT_RIGHT, -1)):
                k = 0.12 if j in (J.KNEE_LEFT, J.KNEE_RIGHT) else 0.22
                loc[j] = loc[j] + np.array([0.0, 0.0, s * k * ph])
        origin = np.array([x, 0.0, z])

        def world(v):
            v = np.asarray(v, dtype=float) * sc
            return origin + v[0] * right + v[1] * UP + v[2] * fwd

        P = np.zeros((N_JOINTS, 3))
        for j, v in loc.items():
            P[j] = world(v)
        sc_c = P[J.SHOULDER_CENTER]
        posture = "sit" if sit > 0.5 else "stand"
        for side, target, S, E, W, H in (
                (1, hand_r, J.SHOULDER_RIGHT, J.ELBOW_RIGHT, J.WRIST_RIGHT, J.HAND_RIGHT),
                (-1, hand_l, J.SHOULDER_LEFT, J.ELBOW_LEFT, J.WRIST_LEFT, J.HAND_LEFT)):
            rest = np.array(REST_HAND[posture]) * np.array([side, 1, 1])
            if target is None:
                rel = rest
                w = 1.0
                tgt = sc_c + sc * (rel[0] * right + rel[1] * UP + rel[2] * fwd)
            elif isinstance(target, tuple) and target and target[0] == "raum":
                rest_t = sc_c + sc * (rest[0] * right + rest[1] * UP + rest[2] * fwd)
                w = target[2] if len(target) > 2 else 1.0
                tgt = (1 - w) * rest_t + w * np.array(target[1], dtype=float)
            else:
                a, b, w = target
                a = rest if a is None else np.array(a) * np.array([side, 1, 1])
                b = rest if b is None else np.array(b) * np.array([side, 1, 1])
                rel = (1 - w) * a + w * b
                tgt = sc_c + sc * (rel[0] * right + rel[1] * UP + rel[2] * fwd)
            P[E], P[W], P[H] = arm_ik(P[S], tgt, side * right, sc)
        return P


def arm_ik(shoulder, hand, outward, sc=1.0):
    """Zwei-Gelenk-Arm: Ellbogen nach außen unten, Handgelenk kurz vor der Hand."""
    a, b, hl = UPPER_ARM * sc, FOREARM * sc, HAND_LEN * sc
    d = hand - shoulder
    dist = np.linalg.norm(d)
    if dist < 1e-6:
        d, dist = -UP * (a + b), a + b
    reach = a + b + hl
    if dist > reach * 0.999:
        hand = shoulder + d / dist * reach * 0.999
        d, dist = hand - shoulder, reach * 0.999
    dirv = d / dist
    wrist = hand - dirv * hl
    dw = wrist - shoulder
    L = max(1e-6, np.linalg.norm(dw))
    L = min(L, a + b - 1e-4)
    dwn = dw / np.linalg.norm(dw)
    x = (a * a - b * b + L * L) / (2 * L)              # Abstand Schulter -> Fußpunkt
    h = np.sqrt(max(0.0, a * a - x * x))
    pole = 0.6 * outward - UP
    pole = pole - (pole @ dwn) * dwn
    pn = np.linalg.norm(pole)
    pole = pole / pn if pn > 1e-6 else np.cross(dwn, outward)
    elbow = shoulder + dwn * x + pole * h
    return elbow, wrist, hand


def hand_raise_weight(person, t):
    """0 = Hand hängt, 1 = Hand neben der Schulter (Geste hand_zeigen)."""
    for g in person.gestures:
        if g.name == "hand_zeigen" and g.t0 <= t <= g.t0 + g.dur:
            r = min(0.3, 0.6 / g.dur) * g.dur
            a, b = t - g.t0, g.t0 + g.dur - t
            return smooth(min(a, b) / r), g.hand
    return None, None


def hand_landmarks(person, t, P=None):
    """{"right": (21, 3)} wahre Handpunkte im Raum, wenn die Szene Finger vorgibt."""
    from .hand import blend, local_landmarks, pose_state, world_landmarks
    if not person.fingers:
        return {}
    w, side = hand_raise_weight(person, t)
    if w is None:
        w, side = 0.0, "right"
    P = person.joints(t) if P is None else P
    x, z, yaw, _ = person.placement(t)
    right, fwd = body_axes(yaw)
    sgn = 1.0 if side == "right" else -1.0
    th = np.pi * w
    up = -UP * np.cos(th) + fwd * np.sin(th)            # Fingerrichtung
    rest_n = -sgn * right                                # hängend: Handfläche zum Bein
    normal = (1 - w) * rest_n + w * fwd
    normal = normal - (normal @ up) * up
    normal /= np.linalg.norm(normal)
    across = np.cross(normal, up) * sgn                  # zur Daumenseite
    # Fingerhaltung: weich zwischen den Schlüsseln überblenden (0,25 s)
    keys = sorted(person.fingers)
    state = pose_state(keys[0][1])
    for (t0, name) in keys:
        if t >= t0:
            state = blend(state, pose_state(name), smooth((t - t0) / 0.25))
    j = J.HAND_RIGHT if side == "right" else J.HAND_LEFT
    local = local_landmarks(state) * (person.size / 1.75)
    return {side: world_landmarks(local, P[j], across, up, normal)}
