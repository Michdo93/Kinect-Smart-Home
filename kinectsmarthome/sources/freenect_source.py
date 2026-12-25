"""Quelle echte Kinect über libfreenect (Kapitel 3 und 4).

libfreenect ruft unsere Funktionen aus seinem eigenen Thread (runloop) auf. Die Bilder
landen in einer Warteschlange mit zwei Plätzen; ist der Leser zu langsam, wird das älteste
verworfen – so wächst die Verzögerung nie an.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Iterator, Optional

import numpy as np

from ..frames import Bundle, DepthFrame, MotionFrame, VideoFrame
from .base import Source

GRAVITY = 9.81


class FreenectSource(Source):
    name = "kinect"

    def __init__(self, index=0, video="rgb", registered=True):
        import freenect as fn                    # erst hier: läuft auch ohne Bindings
        self.fn = fn
        self.index = index
        self.video_kind = video
        self.registered = registered
        self._out: "queue.Queue[Bundle]" = queue.Queue(maxsize=2)
        self._cmd: "queue.Queue" = queue.Queue()
        self._stop = threading.Event()
        self._depth: Optional[DepthFrame] = None
        self._video: Optional[VideoFrame] = None
        self._motion: Optional[MotionFrame] = None
        self._seq = 0
        self._vseq = 0
        self._last_state = 0.0
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="freenect", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def _run(self):
        fn = self.fn

        def on_depth(dev_, data, ts):
            self._seq += 1
            self._depth = DepthFrame(np.array(data, dtype=np.uint16, copy=True), time.monotonic(),
                                     self._seq, self.registered)
            b = Bundle(self._depth, self._video, self._motion)
            try:
                self._out.put_nowait(b)
            except queue.Full:                 # Leser zu langsam: ältestes Bild verwerfen
                try:
                    self._out.get_nowait()
                except queue.Empty:
                    pass
                self._out.put_nowait(b)

        def on_video(dev_, data, ts):
            self._vseq += 1
            self._video = VideoFrame(np.array(data, dtype=np.uint8, copy=True), time.monotonic(),
                                     self._vseq, self.video_kind)

        def body(dev_, ctx_):
            if self._stop.is_set():
                raise fn.Kill
            while not self._cmd.empty():
                kind, value = self._cmd.get_nowait()
                if kind == "led":
                    fn.set_led(dev_, getattr(fn, "LED_" + value.upper()))
                elif kind == "tilt":
                    fn.set_tilt_degs(dev_, float(np.clip(value, -27, 27)))
            now = time.monotonic()
            if now - self._last_state > 0.2:   # alle 0,2 s: Neigung und Beschleunigung lesen
                self._last_state = now
                fn.update_tilt_state(dev_)
                st = fn.get_tilt_state(dev_)
                ax, ay, az = fn.get_mks_accel(st)
                self._motion = MotionFrame(np.array([ax, ay, az]), fn.get_tilt_degs(st), now)

        depth_mode = fn.DEPTH_REGISTERED if self.registered else fn.DEPTH_MM
        video_mode = fn.VIDEO_IR_8BIT if self.video_kind == "ir" else fn.VIDEO_RGB
        try:
            fn.runloop(depth=on_depth, video=on_video, body=body, dev=self.index,
                       depth_mode=depth_mode, video_mode=video_mode) \
                if _runloop_has_modes(fn) else \
                fn.runloop(depth=on_depth, video=on_video, body=body, dev=self.index)
        except Exception as exc:               # noqa: BLE001 – Kinect abgezogen o. Ä.
            self._error = exc
        finally:
            self._stop.set()

    def bundles(self) -> Iterator[Bundle]:
        while not self._stop.is_set() or not self._out.empty():
            try:
                yield self._out.get(timeout=1.0)
            except queue.Empty:
                if self._stop.is_set():
                    break
        err = getattr(self, "_error", None)
        if err:
            raise RuntimeError(f"libfreenect: {err}")

    def set_led(self, name):
        self._cmd.put(("led", name))

    def set_tilt(self, deg):
        self._cmd.put(("tilt", deg))

    def motion(self):
        return self._motion

    def audio_chunks(self, blocksize=1024):
        from ..audio.source import AlsaAudio
        yield from AlsaAudio(blocksize=blocksize).chunks()


def _runloop_has_modes(fn) -> bool:
    import inspect
    try:
        return "depth_mode" in inspect.signature(fn.runloop).parameters
    except (TypeError, ValueError):
        return False
