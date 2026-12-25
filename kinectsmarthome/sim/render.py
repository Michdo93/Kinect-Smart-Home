"""Strahlverfolgung des Simulators: Quader und Kugeln -> Kinect-Tiefenbild (Kapitel 2).

Ein Strahl je Pixel; der erste Treffer bestimmt Entfernung und Farbe. Danach wird daraus,
was eine Kinect v1 liefern würde: Disparitätsstufen, Rauschen, Schatten links neben
Objekten (Projektor 7,5 cm neben der IR-Kamera), Löcher auf Flächen mit ir: false,
Messbereich 0,45 … 6 m.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..camera import KINECT_V1, Intrinsics
from ..depth import mm_to_raw, raw_to_mm
from ..joints import J, NAMES
from .body import hand_landmarks
from .scene import CEILING, FLOOR, WALL, Scene

BASELINE_M = 0.075
LIGHT = np.array([0.3, 0.8, -0.5]) / np.linalg.norm([0.3, 0.8, -0.5])

# (von, nach, Radius in m bei 1,75 m, Anzahl Kugeln, Farbe)
LIMBS = [
    (J.HIP_CENTER, J.SHOULDER_CENTER, 0.135, 7, "shirt"),
    (J.SHOULDER_LEFT, J.SHOULDER_RIGHT, 0.075, 4, "shirt"),
    (J.HIP_LEFT, J.HIP_RIGHT, 0.10, 3, "trousers"),
    (J.SHOULDER_CENTER, J.HEAD, 0.05, 2, "skin"),
    (J.SHOULDER_LEFT, J.ELBOW_LEFT, 0.050, 6, "shirt"),
    (J.SHOULDER_RIGHT, J.ELBOW_RIGHT, 0.050, 6, "shirt"),
    (J.ELBOW_LEFT, J.WRIST_LEFT, 0.042, 6, "skin"),
    (J.ELBOW_RIGHT, J.WRIST_RIGHT, 0.042, 6, "skin"),
    (J.WRIST_LEFT, J.HAND_LEFT, 0.045, 2, "skin"),
    (J.WRIST_RIGHT, J.HAND_RIGHT, 0.045, 2, "skin"),
    (J.HIP_LEFT, J.KNEE_LEFT, 0.075, 7, "trousers"),
    (J.HIP_RIGHT, J.KNEE_RIGHT, 0.075, 7, "trousers"),
    (J.KNEE_LEFT, J.ANKLE_LEFT, 0.055, 8, "trousers"),
    (J.KNEE_RIGHT, J.ANKLE_RIGHT, 0.055, 8, "trousers"),
    (J.ANKLE_LEFT, J.FOOT_LEFT, 0.045, 2, "shoes"),
    (J.ANKLE_RIGHT, J.FOOT_RIGHT, 0.045, 2, "shoes"),
]
HEAD_R = 0.105


def body_spheres(P, size=1.75, colors=None):
    """Gelenke (20, 3) -> Liste (Mitte, Radius, Farbe) im Raum."""
    sc = size / 1.75
    colors = colors or {}
    out = []
    for a, b, r, n, col in LIMBS:
        for k in range(n):
            w = k / (n - 1) if n > 1 else 0.5
            out.append((P[a] * (1 - w) + P[b] * w, r * sc, colors.get(col, (128, 128, 128))))
    out.append((P[J.HEAD], HEAD_R * sc, colors.get("skin", (220, 180, 150))))
    return out


class Renderer:
    def __init__(self, scene: Scene, intr: Intrinsics = KINECT_V1, seed=7):
        self.scene = scene
        self.intr = intr
        self.seed = seed
        rx, ry = intr.rays()
        self.dirs_cam = np.stack([rx, ry, np.ones_like(rx)], axis=-1).astype(np.float64)
        self._dnorm = np.linalg.norm(self.dirs_cam, axis=-1)

    def render(self, t, seq=0, tilt_deg=None) -> Tuple[np.ndarray, np.ndarray, Dict]:
        sc = self.scene
        cam = sc.camera(tilt_deg)
        H, W = self.intr.height, self.intr.width
        z, color, normal, obj = self._static(cam)
        z, color, normal, obj = z.copy(), color.copy(), normal.copy(), obj.copy()
        # --- Personen --------------------------------------------------------------------
        truth_joints, truth_hands = {}, {}
        for pi, p in enumerate(sc.persons):
            if not p.visible(t):
                continue
            P = p.joints(t)
            truth_joints[p.name] = P
            cols = {"shirt": p.shirt, "trousers": p.trousers, "skin": p.skin,
                    "shoes": (40, 35, 30)}
            spheres = body_spheres(P, p.size, cols)
            hands = hand_landmarks(p, t, P)
            if hands:
                truth_hands[p.name] = hands
                for lm in hands.values():
                    palm = lm[[0, 5, 9, 13, 17]].mean(axis=0)
                    spheres.append((palm, 0.042, p.skin))
                    for a in range(1, 21):
                        spheres.append((lm[a], 0.009, p.skin))
            for c_room, r, col in spheres:
                c = cam.to_camera(c_room)
                if c[2] - r < 0.1:
                    continue
                sl = self._sphere_bbox(c, r)
                if sl is None:
                    continue
                d = self.dirs_cam[sl]
                a = (d * d).sum(-1)
                bq = d @ c
                disc = bq * bq - a * (c @ c - r * r)
                hit = disc > 0
                if not hit.any():
                    continue
                s = np.where(hit, (bq - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
                zs = z[sl]
                hit &= s < zs
                if not hit.any():
                    continue
                zs[hit] = s[hit]
                z[sl] = zs
                cs = color[sl]
                cs[hit] = col
                color[sl] = cs
                pc = d[hit] * s[hit][:, None] - c
                ncam = pc / r
                ns = normal[sl]
                ns[hit] = ncam @ cam.R.T
                normal[sl] = ns
                ob = obj[sl]
                ob[hit] = 100 + pi
                obj[sl] = ob
        # --- IR-schluckende Flächen ------------------------------------------------------
        noir = np.zeros((H, W), bool)
        for bi, b in enumerate(sc.boxes):
            if not b.ir:
                noir |= obj == bi
        # --- Projektor: sein Bild liegt auf der Tischplatte --------------------------------
        proj_img = getattr(self, "projector_image", None)
        if sc.projector is not None and proj_img is not None and sc.projector.flaeche:
            x0, z0, x1, z1 = sc.projector.flaeche
            top = (np.abs(normal[..., 1] - 1.0) < 1e-3) & (obj >= 0) & (obj < 100)
            if top.any():
                P = cam.t + (self.dirs_cam[top] * z[top][:, None]) @ cam.R.T
                ph, pw = proj_img.shape[:2]
                pu = (x1 - P[:, 0]) / (x1 - x0) * pw         # Bild-x zur rechten Hand der Person
                pv = (P[:, 2] - z0) / (z1 - z0) * ph         # Bildoberkante zur Kinect
                ok = (pu >= 0) & (pu < pw) & (pv >= 0) & (pv < ph)
                idx = np.flatnonzero(top)[ok]
                tex = proj_img[pv[ok].astype(int), pu[ok].astype(int)].astype(np.float32)
                cflat = color.reshape(-1, 3)
                cflat[idx] = 0.15 * cflat[idx] + 0.85 * tex
                nflat = normal.reshape(-1, 3)
                nflat[idx] = LIGHT                           # selbst leuchtend: keine Schattierung
        # --- Farbbild --------------------------------------------------------------------
        lam = np.clip(normal @ LIGHT, 0, 1)
        shade = 0.55 + 0.45 * lam
        dist = z * self._dnorm
        shade = shade * np.clip(1.15 - 0.05 * dist, 0.75, 1.1)
        rgb = np.clip(color * shade[..., None], 0, 255).astype(np.uint8)
        # --- Tiefe wie die Kinect --------------------------------------------------------
        rng = np.random.default_rng(self.seed * 100003 + seq)
        z_true = (z * 1000.0).astype(np.float32)          # Kamera-z in mm
        raw = mm_to_raw(z_true) + rng.normal(0.0, 0.38, z_true.shape)
        depth = raw_to_mm(np.round(raw)).astype(np.float32)
        depth = np.round(depth)
        depth[(z_true < 450) | (z_true > 6000)] = 0
        depth[noir] = 0
        depth[self._shadow(z)] = 0
        # Kanten: Muster zerfällt an Tiefensprüngen
        jump = np.zeros((H, W), bool)
        dz = np.abs(np.diff(z, axis=1))
        jump[:, 1:] |= dz > 0.08
        jump[:, :-1] |= dz > 0.08
        dz = np.abs(np.diff(z, axis=0))
        jump[1:, :] |= dz > 0.08
        jump[:-1, :] |= dz > 0.08
        depth[jump & (rng.random((H, W)) < 0.35)] = 0
        depth[rng.random((H, W)) < 0.0015] = 0            # vereinzelte Ausfälle
        depth = depth.astype(np.uint16)
        truth = {"t": t, "joints": truth_joints, "hands": truth_hands, "depth_mm": z_true, "object": obj,
                 "camera": cam, "names": NAMES,
                 "persons": [p.name for p in sc.persons if p.name in truth_joints]}
        return depth, rgb, truth

    def _static(self, cam):
        """Raum und Möbel: ändern sich nur mit der Lage der Kinect – einmal rechnen."""
        key = tuple(np.round(cam.R.ravel(), 9)) + tuple(np.round(cam.t, 9))
        if getattr(self, "_static_key", None) == key:
            return self._static_val
        sc = self.scene
        H, W = self.intr.height, self.intr.width
        D = self.dirs_cam @ cam.R.T                       # Strahlrichtungen im Raum
        o = cam.t
        # --- Raum: Austritt aus dem Innenquader -------------------------------------------
        rm = sc.room
        lo = np.array([rm["links"], 0.0, -0.3])
        hi = np.array([rm["rechts"], rm["hoehe"], rm["tiefe"]])
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / D
            t1 = (lo - o) * inv
            t2 = (hi - o) * inv
        tfar = np.maximum(t1, t2)
        tfar = np.where(np.isfinite(tfar), tfar, np.inf)
        axis = np.argmin(tfar, axis=-1)
        z = np.take_along_axis(tfar, axis[..., None], -1)[..., 0]
        hitp = o + D * z[..., None]
        color = np.empty((H, W, 3), np.float32)
        color[:] = WALL
        normal = np.zeros((H, W, 3), np.float32)
        floor = (axis == 1) & (D[..., 1] < 0)
        ceil = (axis == 1) & (D[..., 1] >= 0)
        color[floor] = FLOOR
        color[ceil] = CEILING
        # leichte Bodenfliesen, damit das Farbbild nicht flach ist
        tile = ((np.floor(hitp[..., 0] / 0.5) + np.floor(hitp[..., 2] / 0.5)) % 2) == 0
        color[floor & tile] *= 0.92
        for k in range(3):
            sel = axis == k
            sgn = np.sign(D[..., k])
            normal[..., k][sel] = -sgn[sel]
        obj = np.full((H, W), -1, np.int16)               # -1 Raum, 0… Möbel, 100+ Person
        # --- Möbel -----------------------------------------------------------------------
        for bi, b in enumerate(sc.boxes):
            sl = self._bbox(cam, b.lo, b.hi)
            if sl is None:
                continue
            Ds = D[sl]
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / Ds
                a1 = (b.lo - o) * inv
                a2 = (b.hi - o) * inv
            tn = np.nan_to_num(np.minimum(a1, a2), nan=-np.inf)
            tf = np.nan_to_num(np.maximum(a1, a2), nan=np.inf)
            tnear = tn.max(-1)
            tfar_b = tf.min(-1)
            hit = (tnear <= tfar_b) & (tnear > 0.05) & (tnear < z[sl])
            if not hit.any():
                continue
            ax = np.argmax(tn, -1)
            zs = z[sl]
            zs[hit] = tnear[hit]
            z[sl] = zs
            cs = color[sl]
            cs[hit] = b.color
            color[sl] = cs
            ns = normal[sl]
            nn = np.zeros(ns.shape, np.float32)
            for k in range(3):
                m = hit & (ax == k)
                nn[..., k][m] = -np.sign(Ds[..., k][m])
            ns[hit] = nn[hit]
            normal[sl] = ns
            ob = obj[sl]
            ob[hit] = bi
            obj[sl] = ob

        self._static_key = key
        self._static_val = (z, color, normal, obj)
        return self._static_val

    # ------------------------------------------------------------------------------------
    def _shadow(self, z):
        """Pixel, die der Projektor (7,5 cm daneben) nicht erreicht: Schatten links."""
        H, W = z.shape
        u = np.arange(W, dtype=np.float64)[None, :]
        up = u - self.intr.fx * BASELINE_M / np.maximum(z, 1e-3)   # Spalte im Projektorbild
        # Von rechts nach links: sichtbar nur, wenn up kleiner ist als alles rechts davon.
        rev = up[:, ::-1]
        runmin = np.minimum.accumulate(rev, axis=1)
        prev = np.concatenate([np.full((H, 1), np.inf), runmin[:, :-1]], axis=1)
        occluded = rev > prev + 0.5
        return occluded[:, ::-1]

    def _bbox(self, cam, lo, hi):
        corners = np.array([[x, y, zz] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                            for zz in (lo[2], hi[2])])
        c = cam.to_camera(corners)
        if (c[:, 2] <= 0.05).any():
            return (slice(None), slice(None))
        u = self.intr.fx * c[:, 0] / c[:, 2] + self.intr.cx
        v = self.intr.fy * c[:, 1] / c[:, 2] + self.intr.cy
        u0, u1 = int(max(0, np.floor(u.min()) - 1)), int(min(self.intr.width, np.ceil(u.max()) + 2))
        v0, v1 = int(max(0, np.floor(v.min()) - 1)), int(min(self.intr.height, np.ceil(v.max()) + 2))
        if u0 >= u1 or v0 >= v1:
            return None
        return (slice(v0, v1), slice(u0, u1))

    def _sphere_bbox(self, c, r):
        zc = c[2] - r
        u = self.intr.fx * c[0] / c[2] + self.intr.cx
        v = self.intr.fy * c[1] / c[2] + self.intr.cy
        rp = self.intr.fx * r / zc * 1.15 + 2
        u0, u1 = int(max(0, u - rp)), int(min(self.intr.width, u + rp + 1))
        v0, v1 = int(max(0, v - rp)), int(min(self.intr.height, v + rp + 1))
        if u0 >= u1 or v0 >= v1:
            return None
        return (slice(v0, v1), slice(u0, u1))


def ir_image(depth_mm, seed=3):
    """IR-Bild (8 Bit) mit festem Punktmuster; ohne Tiefe keine Punkte.

    Punkte und Streulicht werden mit der Entfernung dunkler (etwa 1/z²).
    """
    rng = np.random.default_rng(seed)
    H, W = depth_mm.shape
    dots = rng.random((H, W)) < 0.09
    z = depth_mm.astype(np.float32) / 1000.0
    zz = np.maximum(z, 0.5)
    bright = np.where(z > 0, np.clip(1800 / zz ** 2, 40, 255), 0)
    img = np.where(z > 0, 8 + 140 / zz ** 2, 6).astype(np.float32)
    img[dots] = bright[dots]
    img += rng.normal(0, 3, (H, W))
    return np.clip(img, 0, 255).astype(np.uint8)
