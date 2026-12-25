"""Projektion: Tischfläche als Touchscreen – Kalibrierung, Berührung, Oberfläche (Kapitel 24)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from .events import Event

PROJ_SIZE = (1280, 800)            # Breite, Höhe des Projektorbilds
BOARD = (9, 6)                     # innere Ecken des Schachbretts


# --- Projektorbilder -----------------------------------------------------------------------

def chessboard_image(size=PROJ_SIZE, board=BOARD, margin=110):
    """Schachbrett für den Projektor (RGB) und die Projektorpixel seiner inneren Ecken."""
    w, h = size
    nx, ny = board[0] + 1, board[1] + 1
    sq = min((w - 2 * margin) / nx, (h - 2 * margin) / ny)
    ox, oy = (w - sq * nx) / 2, (h - sq * ny) / 2
    img = np.full((h, w, 3), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:                  # Feld oben links schwarz
                cv2.rectangle(img, (int(ox + i * sq), int(oy + j * sq)),
                              (int(ox + (i + 1) * sq) - 1, int(oy + (j + 1) * sq) - 1), (0, 0, 0), -1)
    corners = np.array([[ox + (i + 1) * sq, oy + (j + 1) * sq]
                        for j in range(board[1]) for i in range(board[0])], np.float32)
    return img, corners, (ox, oy, sq)


def dark_image(size=PROJ_SIZE):
    return np.full((size[1], size[0], 3), 18, np.uint8)


@dataclass
class Calibration:
    H: np.ndarray                  # Kamera -> Projektor
    size: Tuple[int, int] = PROJ_SIZE
    error_px: float = 0.0

    def cam_to_proj(self, uv):
        p = self.H @ np.array([uv[0], uv[1], 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def proj_to_cam(self, xy):
        p = np.linalg.inv(self.H) @ np.array([xy[0], xy[1], 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def area_mask(self, shape):
        """Kamerapixel, die im Projektorbild liegen."""
        w, h = self.size
        poly = np.array([self.proj_to_cam(c) for c in ((0, 0), (w, 0), (w, h), (0, h))], np.int32)
        m = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(m, poly, 1)
        return m.astype(bool)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump({
            "H": [[round(float(v), 8) for v in row] for row in self.H],
            "groesse": list(self.size), "fehler_px": round(self.error_px, 2)},
            sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(d["H"], float), tuple(d["groesse"]), float(d.get("fehler_px", 0)))


def calibrate(rgb, board=BOARD, size=PROJ_SIZE) -> Optional[Calibration]:
    """Schachbrett im Farbbild der Kinect finden und die Homographie rechnen."""
    img, proj_pts, (ox, oy, sq) = chessboard_image(size, board)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ok, cam_pts = cv2.findChessboardCorners(gray, board, flags=cv2.CALIB_CB_ADAPTIVE_THRESH)
    if not ok:
        return None
    cam_pts = cv2.cornerSubPix(gray, cam_pts, (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    cam_pts = cam_pts.reshape(-1, 2)
    for attempt in range(2):
        H, _ = cv2.findHomography(cam_pts, proj_pts, 0)
        cal = Calibration(H, size)
        # Prüfen: Das Feld oben links im Projektorbild ist schwarz.
        u, v = cal.proj_to_cam((ox + sq / 2, oy + sq / 2))
        if 0 <= int(v) < gray.shape[0] and 0 <= int(u) < gray.shape[1] and \
                gray[int(v), int(u)] < np.median(gray[gray > 0]):
            break
        cam_pts = cam_pts[::-1].copy()            # verkehrt herum gefunden: umdrehen
    back = cv2.perspectiveTransform(cam_pts.reshape(-1, 1, 2), cal.H).reshape(-1, 2)
    cal.error_px = float(np.mean(np.linalg.norm(back - proj_pts, axis=1)))
    return cal


# --- Berührung -----------------------------------------------------------------------------

@dataclass
class Touch:
    cam: Tuple[int, int]
    proj: Tuple[float, float]
    height_mm: float


class TouchSurface:
    def __init__(self, surface_mm, calib: Calibration, touch_min=6.0, touch_max=40.0,
                 reach_mm=250.0, min_area=150):
        self.surface = surface_mm.astype(np.float32)
        self.calib = calib
        self.touch_min, self.touch_max, self.reach_mm = touch_min, touch_max, reach_mm
        self.min_area = min_area
        area = calib.area_mask(surface_mm.shape) & (surface_mm > 0)
        self.area = area
        er = cv2.erode(area.astype(np.uint8), np.ones((9, 9), np.uint8))
        self._border = area & ~er.astype(bool)    # Rand der Fläche: dort kommt der Arm herein

    def detect(self, depth_mm) -> List[Touch]:
        d = depth_mm.astype(np.float32)
        valid = (d > 0) & self.area
        height = self.surface - d                          # wie weit VOR der Fläche (mm)
        near = valid & (height >= self.touch_min) & (height <= self.reach_mm)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(near.astype(np.uint8), connectivity=8)
        out = []
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < self.min_area:
                continue
            comp = lab == k
            vv, uu = np.nonzero(comp)
            ev, eu = np.nonzero(comp & self._border)       # wo der Arm in die Fläche kommt
            if len(eu) == 0:
                continue
            e = np.array([eu.mean(), ev.mean()])
            i = int(np.argmax((uu - e[0]) ** 2 + (vv - e[1]) ** 2))   # am weitesten weg: Spitze
            tu, tv = int(uu[i]), int(vv[i])
            win = (slice(max(0, tv - 6), tv + 7), slice(max(0, tu - 6), tu + 7))
            h = float(np.median(height[win][comp[win]]))
            if h > self.touch_max:
                continue                                   # schwebt nur
            xy = self.calib.cam_to_proj((tu, tv))          # Kamera -> Projektorpixel
            out.append(Touch((tu, tv), xy, h))
        return out


def learn_surface(frames, calib: Calibration):
    """Median der Tiefe je Pixel (leere Fläche) und das Rauschen (Standardabweichung)."""
    s = np.stack([f.astype(np.float32) for f in frames])
    s[s == 0] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(s, axis=0)
        std = np.nanstd(s, axis=0)
    med = np.nan_to_num(med, nan=0.0)
    area = calib.area_mask(med.shape) & (med > 0)
    med[~area] = 0
    return med.astype(np.uint16), std, area


# --- Oberfläche ----------------------------------------------------------------------------

@dataclass
class Element:
    name: str
    kind: str                      # button | toggle | slider
    rect: Tuple[int, int, int, int]
    text: str
    item: str
    command: str = "ON"
    state: bool = False
    value: int = 0

    def contains(self, xy):
        x, y, w, h = self.rect
        return x <= xy[0] <= x + w and y <= xy[1] <= y + h


class TouchUI:
    def __init__(self, cfg: Dict, size=PROJ_SIZE):
        self.title = cfg.get("titel", "")
        self.dwell = float(cfg.get("verweilen", 0.25))
        self.size = size
        self.elements = [Element(e["name"], e["art"], tuple(e["rechteck"]), e.get("text", e["name"]),
                                 e["item"], str(e.get("befehl", "ON")))
                         for e in cfg.get("elemente", [])]
        self._since: Dict[str, float] = {}
        self._fired: Dict[str, bool] = {}

    @classmethod
    def load(cls, path):
        return cls(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def update(self, touches: List[Touch], t) -> List[Event]:
        out = []
        touched = set()
        for tc in touches:
            for el in self.elements:
                if not el.contains(tc.proj):
                    continue
                touched.add(el.name)
                since = self._since.setdefault(el.name, t)
                if t - since < self.dwell - 1e-6:
                    continue
                extra = {"proj": tuple(int(round(v)) for v in tc.proj),
                         "hoehe_mm": round(tc.height_mm), "item": el.item}
                if el.kind == "slider":
                    x, _, w, _ = el.rect
                    v = int(np.clip(round(100 * (tc.proj[0] - x) / w / 5) * 5, 0, 100))
                    if v != el.value or not self._fired.get(el.name):
                        el.value = v
                        self._fired[el.name] = True
                        out.append(Event(el.name, "value", v, t, "projection", extra=extra))
                elif not self._fired.get(el.name):
                    self._fired[el.name] = True
                    if el.kind == "toggle":
                        el.state = not el.state
                        out.append(Event(el.name, "toggle", "ON" if el.state else "OFF", t,
                                         "projection", extra=extra))
                    else:
                        out.append(Event(el.name, "press", el.command, t, "projection", extra=extra))
        for el in self.elements:
            if el.name not in touched:
                self._since.pop(el.name, None)
                self._fired.pop(el.name, None)
        return out

    def render(self, touches: List[Touch] = ()) -> np.ndarray:
        """Das Bild für den Projektor (RGB)."""
        w, h = self.size
        img = np.full((h, w, 3), 18, np.uint8)
        cv2.putText(img, self.title, (100, 380), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (230, 230, 230), 3,
                    cv2.LINE_AA)
        for el in self.elements:
            x, y, ww, hh = el.rect
            active = el.state if el.kind == "toggle" else False
            col = (255, 160, 40) if active else (90, 90, 110)
            cv2.rectangle(img, (x, y), (x + ww, y + hh), col, -1 if active else 4)
            if el.kind == "slider":
                cv2.rectangle(img, (x, y), (x + int(ww * el.value / 100), y + hh), (255, 160, 40), -1)
            label = f"{el.text} {el.value} %" if el.kind == "slider" else el.text
            cv2.putText(img, label, (x + 24, y + hh // 2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (255, 255, 255), 2, cv2.LINE_AA)
        for tc in touches:
            cv2.circle(img, tuple(int(v) for v in tc.proj), 18, (255, 255, 255), 3, cv2.LINE_AA)
        return img


class ProjectorWindow:
    """Vollbildfenster auf dem Ausgang des Projektors (oder im Simulator: Bild in die Szene)."""

    def __init__(self, src=None, x=0, name="Projektor"):
        self.src, self.name = src, name
        self.sim = hasattr(src, "set_projector_image")
        if not self.sim:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.moveWindow(name, int(x), 0)
            cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(self, rgb):
        if self.sim:
            self.src.set_projector_image(rgb)
        else:
            cv2.imshow(self.name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.waitKey(1)
