"""Quelle Kinect-Hub: tcp://… (ZeroMQ) oder shm://name (gemeinsamer Speicher, Kapitel 16)."""

from __future__ import annotations

from typing import Iterator, Optional

import numpy as np

from ..frames import Bundle, DepthFrame, MotionFrame, VideoFrame
from .base import Source


class HubSource(Source):
    name = "hub"

    def __init__(self, endpoint, topics=("depth", "video", "motion"), timeout_ms=5000):
        self.endpoint = endpoint
        self.shm = None
        self.client = None
        if endpoint.startswith("shm://"):
            from ..hub.shm import DepthShm
            self.shm = DepthShm(endpoint[len("shm://"):])
            self.cmd_endpoint = "tcp://127.0.0.1:5555"
        else:
            from ..hub.client import HubClient
            self.client = HubClient(endpoint, topics, timeout_ms=timeout_ms)
            self.cmd_endpoint = endpoint
        self._video: Optional[VideoFrame] = None
        self._motion: Optional[MotionFrame] = None

    def bundles(self) -> Iterator[Bundle]:
        if self.shm is not None:
            last = None
            while True:
                r = self.shm.wait_new(last, timeout=5.0)
                if r is None:
                    return
                last, t, depth = r
                yield Bundle(DepthFrame(depth, t, last, True))
        for topic, head, arr in self.client.messages(newest=True):
            if topic == "video":
                self._video = VideoFrame(arr, head["t"], head["seq"], head.get("kind", "rgb"))
            elif topic == "motion":
                self._motion = MotionFrame(np.array(head["accel"]), head["tilt"], head["t"],
                                           head.get("led", ""))
            elif topic == "depth":
                yield Bundle(DepthFrame(arr, head["t"], head["seq"], True), self._video,
                             self._motion)

    def motion(self):
        return self._motion

    def set_led(self, name):
        from ..hub.client import send_command
        send_command(self.cmd_endpoint, {"led": name})

    def set_tilt(self, deg):
        from ..hub.client import send_command
        send_command(self.cmd_endpoint, {"tilt": float(deg)})

    def audio_chunks(self, blocksize=1024):
        from ..hub.client import HubAudio
        yield from HubAudio(self.cmd_endpoint).chunks()

    def stop(self):
        if self.client:
            self.client.close()
        if self.shm:
            self.shm.close()
