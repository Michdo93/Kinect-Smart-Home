"""Skelett aus Farbbild und Tiefenbild: Schätzer, Tiefe je Gelenk, Filter, Nummern (Kapitel 9).

1. Ein Schätzer findet die Gelenke im Farbbild (Pixel + Sichtbarkeit + grobe 3D-Lage):
   MediaPipe Pose mit der echten Kinect, SimEstimator im Simulator.
2. SkeletonBuilder liest die Tiefe am Gelenk, rechnet in Meter um, fällt bei fehlender
   Tiefe auf die 3D-Schätzung zurück, filtert und nummeriert die Personen.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .camera import KINECT_V1, Intrinsics
from .geometry import RoomTransform
from .joints import J, N_JOINTS, from_mediapipe

TRACKED, INFERRED = "TRACKED", "INFERRED"

# halbe Körperdicke je Gelenk: die Kinect misst die Oberfläche, das Gelenk liegt dahinter
SURFACE_OFFSET = np.array([
    0.10, 0.10, 0.06, 0.08,          # Hüftmitte, Wirbelsäule, Schultermitte, Kopf
    0.05, 0.04, 0.03, 0.03,          # Schulter, Ellbogen, Handgelenk, Hand links
    0.05, 0.04, 0.03, 0.03,          # … rechts
    0.07, 0.05, 0.04, 0.04,          # Hüfte, Knie, Knöchel, Fuß links
    0.07, 0.05, 0.04, 0.04,          # … rechts
])
MAX_FROM_HIP = 0.8                   # Tiefe so weit hinter/vor der Hüfte: nicht die Person


@dataclass
class PoseEstimate:
    px: np.ndarray                   # (20, 2) Pixel
    visibility: np.ndarray           # (20,) 0 … 1
    world: np.ndarray                # (20, 3) m, relativ zur Hüftmitte, Kamera-Achsen


@dataclass
class Skeleton:
    id: int
    t: float
    cam: np.ndarray                  # (20, 3) Kamerakoordinaten (m)
    room: np.ndarray                 # (20, 3) Raumkoordinaten (m)
    states: List[str]
    px: np.ndarray

    @property
    def tracked(self) -> int:
        return sum(s == TRACKED for s in self.states)

    def __getitem__(self, j):
        return self.room[j]

    @property
    def position(self):
        """Standort auf dem Boden (x, z)."""
        return float(self.room[J.HIP_CENTER, 0]), float(self.room[J.HIP_CENTER, 2])


class OneEuroFilter:
    """Casiez, Roussel, Vogel (2012): glättet in Ruhe stark, bei Bewegung kaum."""

    def __init__(self, min_cutoff=1.5, beta=0.3, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t, x):
        if self._t is None or t <= self._t:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self._t
        dx = (x - self._x) / dt                              # Geschwindigkeit
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx           # ... selbst geglättet
        a = self._alpha(self.min_cutoff + self.beta * np.abs(self._dx), dt)
        self._x = a * x + (1 - a) * self._x                  # Tiefpass mit variabler Grenze
        self._t = t
        return self._x


# --- Schätzer ----------------------------------------------------------------------------

class SimEstimator:
    """Ersetzt im Simulator das neuronale Netz: wahre Gelenke -> Pixel (verrauscht)."""

    name = "simulator"

    def __init__(self, intr: Intrinsics = KINECT_V1, noise_px=1.5, num_poses=2, seed=11):
        self.intr = intr
        self.noise_px = noise_px
        self.num_poses = num_poses
        self.rng = np.random.default_rng(seed)

    def estimate(self, bundle) -> List[PoseEstimate]:
        truth = bundle.truth
        cam: RoomTransform = truth["camera"]
        zt = truth["depth_mm"] / 1000.0
        out = []
        for name, P in truth["joints"].items():
            pc = cam.to_camera(P)
            if (pc[:, 2] < 0.3).any():
                continue
            u = self.intr.fx * pc[:, 0] / pc[:, 2] + self.intr.cx
            v = self.intr.fy * pc[:, 1] / pc[:, 2] + self.intr.cy
            inside = (u >= 0) & (u < self.intr.width) & (v >= 0) & (v < self.intr.height)
            if inside.sum() < 8:
                continue
            vis = np.where(inside, 0.95, 0.05)
            for j in range(N_JOINTS):
                if not inside[j]:
                    continue
                surf = zt[int(v[j]), int(u[j])]
                if surf < pc[j, 2] - SURFACE_OFFSET[j] - 0.12:   # etwas davor: verdeckt
                    vis[j] = 0.3
            px = np.stack([u, v], 1) + self.rng.normal(0, self.noise_px, (N_JOINTS, 2))
            world = pc - pc[J.HIP_CENTER] + self.rng.normal(0, 0.02, (N_JOINTS, 3))
            out.append((pc[J.HIP_CENTER, 2], PoseEstimate(px, vis, world)))
        out.sort(key=lambda e: e[0])
        return [e for _, e in out[: self.num_poses]]


class MediaPipeEstimator:
    """MediaPipe Pose Landmarker (Tasks-API) im VIDEO-Modus."""

    name = "mediapipe"

    def __init__(self, model_path, num_poses=1, min_conf=0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} fehlt – bash 03-installation/modell_laden.sh lite")
        self.mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_poses=num_poses,
            min_pose_detection_confidence=min_conf, min_tracking_confidence=min_conf)
        self._lm = vision.PoseLandmarker.create_from_options(opts)
        self._last_ms = -1

    def estimate(self, bundle) -> List[PoseEstimate]:
        rgb = bundle.video.data
        h, w = rgb.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        ms = max(self._last_ms + 1, int(bundle.t * 1000))   # muss streng steigen
        self._last_ms = ms
        res = self._lm.detect_for_video(img, ms)
        out = []
        for lms, wls in zip(res.pose_landmarks, res.pose_world_landmarks):
            p = np.array([[l.x * w, l.y * h, l.visibility] for l in lms])
            wl = np.array([[l.x, l.y, l.z] for l in wls])
            k = from_mediapipe(np.hstack([p, wl]))
            world = k[:, 3:6] - k[J.HIP_CENTER, 3:6]
            out.append(PoseEstimate(k[:, :2], np.clip(k[:, 2], 0, 1), world))
        return out

    def close(self):
        self._lm.close()


def make_estimator(bundle, cfg=None, intr=KINECT_V1):
    """Simulator-Bild mit Wahrheit -> SimEstimator, sonst MediaPipe."""
    cfg = (cfg or {}).get("skelett", {})
    if bundle.truth.get("joints") is not None:
        return SimEstimator(intr, num_poses=max(1, int(cfg.get("num_poses", 2))))
    from .config import repo_path
    return MediaPipeEstimator(repo_path(cfg.get("model", "models/pose_landmarker_lite.task")),
                              int(cfg.get("num_poses", 1)))


# --- Builder -----------------------------------------------------------------------------

class SkeletonBuilder:
    def __init__(self, room: RoomTransform, intr: Intrinsics = KINECT_V1, min_cutoff=1.5,
                 beta=0.3, win=3, min_visibility=0.5, max_jump=0.6):
        self.room = room
        self.intr = intr
        self.win = win
        self.min_visibility = min_visibility
        self.max_jump = max_jump
        self.min_cutoff, self.beta = min_cutoff, beta
        self._filters: Dict[int, OneEuroFilter] = {}
        self._last: Dict[int, tuple] = {}             # id -> (t, Hüfte im Raum)
        self._next_id = 1

    def sample_depth(self, depth_mm, u, v) -> Optional[float]:
        iu, iv = int(round(u)), int(round(v))
        h, w = depth_mm.shape
        if not (0 <= iu < w and 0 <= iv < h):
            return None
        r = self.win                                     # 3 Pixel: Fenster 7 x 7
        patch = depth_mm[max(0, iv - r):iv + r + 1, max(0, iu - r):iu + r + 1]
        valid = patch[(patch > 0) & (patch < 8000)]
        if valid.size < 3:
            return None
        # Gelenke liegen oft an Körperkanten: nur den VORDEREN Tiefencluster nehmen,
        # statt Person und Wand dahinter zu mitteln.
        near = np.percentile(valid, 20)
        fg = valid[valid <= near + 150]
        return float(np.median(fg)) / 1000.0

    def lift(self, est: PoseEstimate, depth_mm):
        """Pixel + Tiefe -> (20, 3) Kamerakoordinaten und Zustand je Gelenk."""
        fx, fy, cx, cy = self.intr.fx, self.intr.fy, self.intr.cx, self.intr.cy
        cam = np.zeros((N_JOINTS, 3))
        ok = np.zeros(N_JOINTS, bool)
        for j in range(N_JOINTS):
            if est.visibility[j] < self.min_visibility:
                continue
            u, v = est.px[j]
            z = self.sample_depth(depth_mm, u, v)
            if z is None:
                continue
            z += SURFACE_OFFSET[j]
            cam[j] = ((u - cx) * z / fx, (v - cy) * z / fy, z)
            ok[j] = True
        # Bezugspunkt Hüfte: gemessen, sonst aus den gemessenen Gelenken und der Schätzung
        if ok[J.HIP_CENTER]:
            hip = cam[J.HIP_CENTER]
        elif ok.any():
            hip = np.median(cam[ok] - est.world[ok], axis=0)
        else:
            return None, None
        far = ok & (np.abs(cam[:, 2] - hip[2]) > MAX_FROM_HIP)   # Tiefe passt nicht zur Hüfte
        ok &= ~far                                       # gehört nicht zur Person
        if ok.sum() >= 3 and not ok[J.HIP_CENTER]:
            hip = np.median(cam[ok] - est.world[ok], axis=0)
        cam[~ok] = hip + est.world[~ok]                  # Rückfall: Schätzung relativ zur Hüfte
        states = [TRACKED if o else INFERRED for o in ok]
        return cam, states

    def _assign_id(self, t, hip_room) -> int:
        best, best_d = None, self.max_jump
        for pid, (t_last, h) in self._last.items():
            d = float(np.linalg.norm((hip_room - h)[[0, 2]]))
            if d < best_d and t - t_last < 2.0:
                best, best_d = pid, d
        if best is None:
            best = self._next_id
            self._next_id += 1
        return best

    def build(self, estimates, depth_mm, t) -> List[Skeleton]:
        out, used = [], set()
        for est in estimates:
            cam, states = self.lift(est, depth_mm)
            if cam is None:
                continue
            room = self.room.to_room(cam)
            pid = self._assign_id(t, room[J.HIP_CENTER])
            if pid in used:
                pid = self._next_id
                self._next_id += 1
            used.add(pid)
            f = self._filters.setdefault(pid, OneEuroFilter(self.min_cutoff, self.beta))
            cam_f = f(t, cam.reshape(-1)).reshape(N_JOINTS, 3)
            room_f = self.room.to_room(cam_f)
            self._last[pid] = (t, room_f[J.HIP_CENTER])
            out.append(Skeleton(pid, t, cam_f, room_f, states, est.px))
        for pid in [p for p, (tl, _) in self._last.items() if t - tl > 2.0]:
            self._last.pop(pid)
            self._filters.pop(pid, None)
        return out


class SkeletonTracker:
    """Schätzer + Builder in einem; wertet auf Wunsch nur jedes n-te Bild aus."""

    def __init__(self, room, cfg=None, intr=KINECT_V1):
        self.cfg = cfg or {}
        sk = self.cfg.get("skelett", {})
        self.every = max(1, int(sk.get("alle_n_bilder", 1)))
        self.builder = SkeletonBuilder(room, intr, float(sk.get("min_cutoff", 1.5)),
                                       float(sk.get("beta", 0.3)))
        self.intr = intr
        self.estimator = None
        self.skeletons: List[Skeleton] = []
        self.times: List[float] = []
        self._n = 0

    def update(self, bundle) -> List[Skeleton]:
        self._n += 1
        if self.estimator is None:
            self.estimator = make_estimator(bundle, self.cfg, self.intr)
        if (self._n - 1) % self.every:
            return self.skeletons
        t0 = time.perf_counter()
        est = self.estimator.estimate(bundle)
        self.skeletons = self.builder.build(est, bundle.depth.data, bundle.t)
        self.times.append(time.perf_counter() - t0)
        return self.skeletons


def draw(bgr, sk: Skeleton, intr=KINECT_V1):
    """Skelett ins Bild: grün gemessen, gelb geschätzt."""
    import cv2
    from .joints import BONES
    pts = {}
    for j in range(N_JOINTS):
        x, y, z = sk.cam[j]
        if z > 0:
            pts[j] = (int(intr.fx * x / z + intr.cx), int(intr.fy * y / z + intr.cy))
    for a, b in BONES:
        if a in pts and b in pts:
            cv2.line(bgr, pts[a], pts[b], (200, 200, 200), 2, cv2.LINE_AA)
    for j, p in pts.items():
        col = (0, 220, 0) if sk.states[j] == TRACKED else (0, 220, 255)
        cv2.circle(bgr, p, 4, col, -1, cv2.LINE_AA)
    if J.HEAD in pts:
        cv2.putText(bgr, f"#{sk.id} {sk.room[J.HEAD, 1]:.2f} m", (pts[J.HEAD][0] + 8,
                    pts[J.HEAD][1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return bgr
