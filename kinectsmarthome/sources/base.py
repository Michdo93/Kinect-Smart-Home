"""Gemeinsame Schnittstelle aller Quellen."""

from __future__ import annotations

from typing import Iterator, Optional

from ..camera import KINECT_V1, Intrinsics
from ..frames import Bundle, MotionFrame


class Source:
    """Liefert Bundles (Tiefe + Farbe + Bewegung); als Kontextmanager benutzen."""

    name = "quelle"
    realtime = True
    intrinsics: Intrinsics = KINECT_V1
    fps = 30.0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        pass

    def stop(self):
        pass

    def bundles(self) -> Iterator[Bundle]:
        raise NotImplementedError

    # --- Motor, LED, Ton (nicht jede Quelle kann alles) -----------------------------------
    def set_led(self, name: str):
        pass

    def set_tilt(self, deg: float):
        raise NotImplementedError(f"{self.name}: kein Motor")

    def motion(self) -> Optional[MotionFrame]:
        return None

    def audio_chunks(self, blocksize=1024):
        raise NotImplementedError(f"{self.name}: kein Ton")
