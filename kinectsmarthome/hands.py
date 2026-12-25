"""Hände: 21 Punkte je Hand, 3D aus Bild und Tiefe, Finger zählen, Pinch (Kapitel 10)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np

from .camera import KINECT_V1, Intrinsics
from .events import Event
from .geometry import RoomTransform

WRIST = 0
THUMB, INDEX, MIDDLE, RING, PINKY = (1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), \
    (13, 14, 15, 16), (17, 18, 19, 20)
PALM = (0, 5, 9, 13, 17)                           # Handgelenk und vier Grundgelenke
FINGER_NAMES = ("daumen", "zeige", "mittel", "ring", "klein")


@dataclass
class HandLandmarks:
    px: np.ndarray            # (21, 2) Pixel
    world: np.ndarray         # (21, 3) m, Form der Hand (Ursprung: Handmitte)
    label: str                # Körperseite: "right" | "left"
    score: float = 1.0


@dataclass
class Hand:
    label: str
    t: float
    cam: np.ndarray           # (21, 3) Kamerakoordinaten
    room: np.ndarray          # (21, 3) Raumkoordinaten
    source: str               # "tiefe" | "groesse"
    fingers: List[str]
    pinch_mm: float

    @property
    def palm(self):
        return self.room[list(PALM)].mean(axis=0)

    @property
    def count(self) -> int:
        return len(self.fingers)


class MediaPipeHandEstimator:
    def __init__(self, model_path, num_hands=2, mirrored=False):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} fehlt – bash 03-installation/modell_laden.sh haende")
        self.mp = mp
        self.mirrored = mirrored
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands)
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ms = -1

    def estimate(self, bundle) -> List[HandLandmarks]:
        rgb = bundle.video.data
        h, w = rgb.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        ms = max(self._last_ms + 1, int(bundle.t * 1000))
        self._last_ms = ms
        res = self._lm.detect_for_video(img, ms)
        out = []
        for lms, wls, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
            label = hd[0].category_name.lower()            # "left" | "right"
            if not self.mirrored:                          # MediaPipe erwartet ein Selfie-Bild
                label = "right" if label == "left" else "left"
            px = np.array([[l.x * w, l.y * h] for l in lms])
            world = np.array([[l.x, l.y, l.z] for l in wls])
            out.append(HandLandmarks(px, world, label, float(hd[0].score)))
        return out


class SimHandEstimator:
    """Simulator: wahre Handpunkte -> Pixel (verrauscht) und Form in Metern."""

    def __init__(self, intr: Intrinsics = KINECT_V1, noise_px=1.0, noise_m=0.001, seed=5, min_width_px=6.0):
        self.intr = intr
        self.noise_px, self.noise_m = noise_px, noise_m
        self.min_width_px = min_width_px
        self.rng = np.random.default_rng(seed)

    def estimate(self, bundle) -> List[HandLandmarks]:
        cam: RoomTransform = bundle.truth["camera"]
        zt = bundle.truth["depth_mm"] / 1000.0
        out = []
        for hands in bundle.truth.get("hands", {}).values():
            for label, P in hands.items():
                pc = cam.to_camera(P)
                if (pc[:, 2] < 0.3).any():
                    continue
                u = self.intr.fx * pc[:, 0] / pc[:, 2] + self.intr.cx
                v = self.intr.fy * pc[:, 1] / pc[:, 2] + self.intr.cy
                if not ((u >= 0) & (u < self.intr.width) & (v >= 0) & (v < self.intr.height)).all():
                    continue
                c = pc[list(PALM)].mean(axis=0)
                cu, cv = int(np.mean(u[list(PALM)])), int(np.mean(v[list(PALM)]))
                if zt[cv, cu] < c[2] - 0.15:               # Hand verdeckt
                    continue
                w_px = np.hypot(u[5] - u[17], v[5] - v[17])
                if w_px < self.min_width_px:               # von der Kante: kein Handbild
                    continue
                px = np.stack([u, v], 1) + self.rng.normal(0, self.noise_px, (21, 2))
                world = pc - pc.mean(axis=0) + self.rng.normal(0, self.noise_m, (21, 3))
                out.append(HandLandmarks(px, world, label))
        return out


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)),
                                              -1, 1))))


def extended_fingers(P) -> List[str]:
    """Gestreckt: Mittel- und Endgelenk fast gerade; Daumen zusätzlich weit vom Zeigefinger."""
    out = []
    for name, (a, b, c, d) in zip(FINGER_NAMES, (THUMB, INDEX, MIDDLE, RING, PINKY)):
        if name == "daumen":
            ok = (_angle(P[a], P[b], P[c]) > 150 and _angle(P[b], P[c], P[d]) > 150
                  and np.linalg.norm(P[d] - P[INDEX[0]]) >= 0.045)
        else:
            ok = _angle(P[a], P[b], P[c]) > 150 and _angle(P[b], P[c], P[d]) > 150
        if ok:
            out.append(name)
    return out


class HandBuilder:
    def __init__(self, room: RoomTransform, intr: Intrinsics = KINECT_V1, win=3):
        self.room, self.intr, self.win = room, intr, win

    def palm_depth(self, depth_mm, palm_px) -> Optional[float]:
        vals = []
        r = self.win
        h, w = depth_mm.shape
        for u, v in palm_px:
            iu, iv = int(round(u)), int(round(v))
            if 0 <= iu < w and 0 <= iv < h:
                patch = depth_mm[max(0, iv - r):iv + r + 1, max(0, iu - r):iu + r + 1]
                vals.append(patch[(patch > 0) & (patch < 8000)])
        valid = np.concatenate(vals) if vals else np.zeros(0)
        if valid.size < 5:
            return None
        near = np.percentile(valid, 20)                  # vorderer Cluster: die Handfläche
        fg = valid[valid <= near + 60]
        return float(np.median(fg)) / 1000.0 + 0.012     # halbe Handdicke

    def build(self, lm: HandLandmarks, depth_mm, t, force_size=False) -> Hand:
        fx, fy, cx, cy = self.intr.fx, self.intr.fy, self.intr.cx, self.intr.cy
        px = lm.px
        palm_px = px[list(PALM)]                           # Handgelenk und vier Grundgelenke
        z = None if force_size else self.palm_depth(depth_mm, palm_px)
        source = "tiefe"
        w_px = float(np.linalg.norm(px[INDEX[0]] - px[PINKY[0]]))       # Breite im Bild
        w_m = float(np.linalg.norm(lm.world[INDEX[0]] - lm.world[PINKY[0]]))  # ... und in Metern
        z_size = self.intr.fx * w_m / max(w_px, 1.0)       # Entfernung aus der Größe
        if z is None or abs(z - z_size) > 0.5 * z_size:
            z, source = z_size, "groesse"                  # keine passende Tiefe: Größe nehmen
        c = palm_px.mean(axis=0)
        anchor = np.array([(c[0] - cx) * z / fx, (c[1] - cy) * z / fy, z])
        pts_cam = anchor + (lm.world - lm.world[list(PALM)].mean(axis=0))
        fingers = extended_fingers(lm.world)
        pinch = float(np.linalg.norm(lm.world[THUMB[3]] - lm.world[INDEX[3]])) * 1000
        return Hand(lm.label, t, pts_cam, self.room.to_room(pts_cam), source, fingers, pinch)


class HandGestures:
    """Fingerzahl (stabil: 70 % der Bilder der letzten 0,5 s) und Pinch mit Hysterese."""

    def __init__(self, window=0.5, agree=0.7, pinch_on=25.0, pinch_off=45.0, min_index=0.05,
                 pinch_hold=0.2):
        self.window, self.agree, self.pinch_hold = window, agree, pinch_hold
        self._close_since: Dict[str, Optional[float]] = {}
        self.pinch_on, self.pinch_off, self.min_index = pinch_on, pinch_off, min_index
        self._counts: Dict[str, Deque] = {}
        self._reported: Dict[str, Optional[int]] = {}
        self._pinch: Dict[str, bool] = {}

    def update(self, hands: List[Hand], t) -> List[Event]:
        out = []
        for h in hands:
            q = self._counts.setdefault(h.label, deque())
            q.append((t, h.count))
            while q and t - q[0][0] > self.window:
                q.popleft()
            vals = [c for _, c in q]
            if q and t - q[0][0] >= self.window - 0.05:
                best = max(set(vals), key=vals.count)
                if vals.count(best) >= self.agree * len(vals) and best != self._reported.get(h.label):
                    self._reported[h.label] = best
                    out.append(Event("finger", "count", best, t, "hand", extra={"hand": h.label}))
            palm = h.cam[list(PALM)].mean(axis=0)
            index_out = np.linalg.norm(h.cam[INDEX[3]] - palm) >= self.min_index
            on = self._pinch.get(h.label, False)
            close = h.pinch_mm < self.pinch_on and index_out
            since = self._close_since.get(h.label)
            since = (since if since is not None else t) if close else None
            self._close_since[h.label] = since
            if not on and close and t - since >= self.pinch_hold - 1e-6:
                self._pinch[h.label] = True
                out.append(Event("pinch", "start", round(h.pinch_mm), t, "hand",
                                 extra={"hand": h.label}))
            elif on and h.pinch_mm > self.pinch_off:
                self._pinch[h.label] = False
                out.append(Event("pinch", "end", round(h.pinch_mm), t, "hand",
                                 extra={"hand": h.label}))
        return out


def make_hand_estimator(bundle, cfg=None, intr=KINECT_V1):
    hc = (cfg or {}).get("haende", {})
    if "hands" in bundle.truth:
        return SimHandEstimator(intr)
    from .config import repo_path
    return MediaPipeHandEstimator(repo_path(hc.get("model", "models/hand_landmarker.task")),
                                  int(hc.get("anzahl", 2)), bool(hc.get("gespiegelt", False)))
