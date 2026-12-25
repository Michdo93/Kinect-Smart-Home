"""Quelle Simulator: rendert eine Szene aus sim/szenen/ (Kapitel 2)."""

from __future__ import annotations

import time
from typing import Iterator

import numpy as np

from ..frames import Bundle, DepthFrame, MotionFrame, VideoFrame
from ..geometry import accel_for
from ..sim.render import Renderer, ir_image
from ..sim.scene import load_scene
from .base import Source

MOTOR_DEG_PER_S = 15.0


class SimSource(Source):
    name = "simulator"

    def __init__(self, scene, fast=False, video="rgb", loop=False, fps=None, start=0.0,
                 seed=7, until=None, tilt=None):
        self.scene = load_scene(scene) if isinstance(scene, str) else scene
        self.fast = fast
        self.realtime = not fast
        self.video_kind = video
        self.loop = loop
        self.fps = float(fps or self.scene.fps)
        self.t = float(start)
        self.until = self.scene.duration if until is None else float(until)
        self.renderer = Renderer(self.scene, self.intrinsics, seed)
        self._tilt = self.scene.cam_tilt if tilt is None else float(tilt)
        self._tilt_target = self._tilt
        self._led = "green"
        self.led_history = []
        self._seq = 0

    # --- Projektor (Kapitel 24): das Bild, das er gerade zeigt (RGB) ------------------------
    def set_projector_image(self, img_rgb):
        self.renderer.projector_image = img_rgb

    # --- Motor und LED -------------------------------------------------------------------
    def set_led(self, name):
        self._led = name
        self.led_history.append(name)

    def set_tilt(self, deg):
        self._tilt_target = float(np.clip(deg, -27, 27))

    def _advance_motor(self, dt):
        step = MOTOR_DEG_PER_S * dt
        diff = self._tilt_target - self._tilt
        self._tilt += float(np.clip(diff, -step, step))

    def motion(self) -> MotionFrame:
        a = accel_for(self._tilt, self.scene.cam_roll)
        return MotionFrame(a, round(self._tilt * 2) / 2, self.t, self._led)

    @property
    def moving(self) -> bool:
        return abs(self._tilt_target - self._tilt) > 1e-6

    # --- Bilder --------------------------------------------------------------------------
    def frame_at(self, t) -> Bundle:
        depth, rgb, truth = self.renderer.render(t, self._seq, self._tilt)
        if self.video_kind == "ir":
            video = VideoFrame(ir_image(depth), t, self._seq, "ir")
        else:
            video = VideoFrame(rgb, t, self._seq, "rgb")
        b = Bundle(DepthFrame(depth, t, self._seq, True), video, self.motion(), truth)
        return b

    def bundles(self) -> Iterator[Bundle]:
        dt = 1.0 / self.fps
        t_wall = time.monotonic()
        while True:
            if self.t > self.until + 1e-9:
                if not self.loop:
                    return
                self.t = 0.0
            b = self.frame_at(self.t)
            yield b
            self._seq += 1
            self._advance_motor(dt)
            self.t = round(self.t + dt, 6)
            if self.realtime:
                t_wall += dt
                wait = t_wall - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                else:
                    t_wall = time.monotonic()

    def audio_chunks(self, blocksize=1024):
        from ..audio.source import SimAudio
        yield from SimAudio(self.scene, fast=self.fast, blocksize=blocksize,
                            loop=self.loop).chunks()
