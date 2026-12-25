"""Quelle Aufnahme: spielt eine .npz aus aufnehmen.py ab (Kapitel 4)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import numpy as np

from ..frames import Bundle, DepthFrame, MotionFrame, VideoFrame
from .base import Source


def save_recording(path, bundles):
    """Bundles -> komprimierte .npz (Tiefe, Farbe, Zeit, Beschleunigung, Neigung)."""
    bundles = list(bundles)
    depth = np.stack([b.depth.data for b in bundles])
    video = np.stack([b.video.data for b in bundles]) if bundles[0].video else np.zeros(0)
    t = np.array([b.depth.t for b in bundles])
    accel = np.stack([b.motion.accel if b.motion else np.zeros(3) for b in bundles])
    tilt = np.array([b.motion.tilt_deg if b.motion else 0.0 for b in bundles])
    kind = bundles[0].video.kind if bundles[0].video else "rgb"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, depth=depth, video=video, t=t, accel=accel, tilt=tilt,
                        kind=np.array(kind))
    return len(bundles)


class ReplaySource(Source):
    name = "aufnahme"

    def __init__(self, path, fast=False, loop=False):
        self.path = Path(path)
        d = np.load(self.path, allow_pickle=False)
        self.depth, self.video, self.ts = d["depth"], d["video"], d["t"]
        self.accel, self.tilt = d["accel"], d["tilt"]
        self.kind = str(d["kind"]) if "kind" in d else "rgb"
        self.realtime = not fast
        self.loop = loop
        if len(self.ts) > 1:
            self.fps = float((len(self.ts) - 1) / max(1e-6, self.ts[-1] - self.ts[0]))

    def bundles(self) -> Iterator[Bundle]:
        seq = 0
        while True:
            t_wall = time.monotonic()
            t0 = self.ts[0]
            for i in range(len(self.ts)):
                t = float(self.ts[i])
                if self.realtime:
                    wait = t_wall + (t - t0) - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                video = VideoFrame(self.video[i], t, seq, self.kind) if self.video.size else None
                yield Bundle(DepthFrame(self.depth[i], t, seq, True), video,
                             MotionFrame(self.accel[i], float(self.tilt[i]), t))
                seq += 1
            if not self.loop:
                return
