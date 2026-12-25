"""Raumkoordinaten: Lage der Kinect im Raum, Fußboden per RANSAC (Kapitel 7)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

FLIP = np.diag([1.0, -1.0, 1.0])          # Kamera (y unten) -> Raum (y oben)
GRAVITY = 9.81


def rot_x(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_z(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class RoomTransform:
    R: np.ndarray
    t: np.ndarray

    @classmethod
    def from_tilt(cls, height_m, tilt_deg=0.0, roll_deg=0.0):
        R = FLIP @ rot_x(tilt_deg) @ rot_z(-roll_deg)
        return cls(R, np.array([0.0, height_m, 0.0]))

    def to_room(self, p_cam):
        return np.asarray(p_cam) @ self.R.T + self.t

    def to_camera(self, p_room):
        return (np.asarray(p_room) - self.t) @ self.R      # R ist orthogonal: R^-1 = R^T

    @property
    def height_m(self) -> float:
        return float(self.t[1])

    @property
    def up_camera(self) -> np.ndarray:
        """Raum-„oben“ in Kamerakoordinaten."""
        return self.R[1, :]

    @property
    def tilt_deg(self) -> float:
        """Blick gegen die Waagerechte, negativ = nach unten."""
        n = self.up_camera
        return float(np.degrees(np.arctan2(n[2], np.hypot(n[0], n[1]))))

    @property
    def roll_deg(self) -> float:
        n = self.up_camera
        return float(np.degrees(np.arctan2(n[0], -n[1])))


def accel_for(tilt_deg, roll_deg=0.0):
    """Was der Beschleunigungssensor bei dieser Lage misst (m/s², Achsen wie libfreenect)."""
    t, r = np.radians(tilt_deg), np.radians(roll_deg)
    return np.array([GRAVITY * np.sin(r) * np.cos(t), GRAVITY * np.cos(r) * np.cos(t),
                     GRAVITY * np.sin(t)])


def tilt_from_accel(accel):
    """Beschleunigung -> (Neigung, Schräglage) in Grad."""
    ax, ay, az = (float(a) for a in accel)
    tilt = np.degrees(np.arctan2(az, np.hypot(ax, ay)))
    roll = np.degrees(np.arctan2(ax, ay))
    return float(tilt), float(roll)


def ransac_plane(pts, normal_hint=(0.0, 1.0, 0.0), max_angle_deg=30.0, threshold=0.02,
                 iterations=300, seed=1):
    """Ebene n·p + d = 0 mit den meisten Punkten innerhalb threshold (m)."""
    rng = np.random.default_rng(seed)
    normal_hint = np.asarray(normal_hint, dtype=float)
    normal_hint /= np.linalg.norm(normal_hint)
    cos_max = np.cos(np.radians(max_angle_deg))
    n_pts = len(pts)
    best, best_count = None, 0
    for _ in range(iterations):
        a, b, c = pts[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue                                  # drei Punkte auf einer Linie
        n /= norm
        if np.dot(n, normal_hint) < 0:
            n = -n
        if np.dot(n, normal_hint) < cos_max:
            continue                                  # zu steil: Wand, kein Boden
        d = -n @ a
        count = int(np.count_nonzero(np.abs(pts @ n + d) < threshold))
        if count > best_count:
            best_count, best = count, (n, d)
    if best is None:
        return None
    n, d = best
    inl = pts[np.abs(pts @ n + d) < threshold]        # Feinschliff: Ausgleichsebene
    c = inl.mean(axis=0)
    _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
    n = vt[2] if np.dot(vt[2], normal_hint) > 0 else -vt[2]
    return n, float(-n @ c), inl


def fit_floor(pts_cam, tilt_hint_deg=0.0, min_height=0.2, tries=3, **kw):
    """Fußboden in Kamerakoordinaten finden und daraus die Raumlage bauen.

    Liegt die gefundene Ebene über der Kamera (Decke, Tischplatte) oder kaum 20 cm unter
    ihr, werden ihre Punkte entfernt und es wird erneut gesucht.
    Liefert (RoomTransform, Bodenpunkte) oder (None, leeres Array)."""
    t = np.radians(tilt_hint_deg)
    up_cam = np.array([0.0, -np.cos(t), np.sin(t)])     # grob: „oben“ in Kamerakoordinaten
    pts = pts_cam
    for _ in range(tries):
        if len(pts) < 100:
            break
        res = ransac_plane(pts, normal_hint=up_cam, **kw)
        if res is None:
            break
        n, d, inl = res                # n · p + d = 0, n zeigt nach oben, d = Höhe
        if d < min_height:             # über der Kamera oder zu knapp darunter
            pts = pts[np.abs(pts @ n + d) >= kw.get("threshold", 0.02)]
            continue
        tilt = float(np.degrees(np.arctan2(n[2], np.hypot(n[0], n[1]))))
        roll = float(np.degrees(np.arctan2(n[0], -n[1])))
        return RoomTransform.from_tilt(float(d), tilt, roll), inl
    return None, np.empty((0, 3))


def save_room(room: RoomTransform, path, source="", **extra):
    data = {"R": [[round(float(v), 6) for v in row] for row in room.R],
            "t": [round(float(v), 4) for v in room.t], "source": source,
            "height_m": round(room.height_m, 3), "tilt_deg": round(room.tilt_deg, 2),
            "roll_deg": round(room.roll_deg, 2)}
    data.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False,
                                         default_flow_style=None),
                          encoding="utf-8")


def load_room(path="data/raum.yaml", default_height=1.0, tilt_deg=0.0) -> RoomTransform:
    """data/raum.yaml laden; fehlt sie, gilt: Kinect waagerecht in default_height."""
    p = Path(path)
    if p.exists():
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        return RoomTransform(np.array(d["R"], dtype=float), np.array(d["t"], dtype=float))
    return RoomTransform.from_tilt(default_height, tilt_deg)
