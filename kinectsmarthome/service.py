"""Der gemeinsame Dienst für Gateway (Ansatz A) und Fernbedienung (Ansatz B, Kapitel 18)."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable, List, Optional

from .config import repo_path
from .events import Event
from .feedback import SIGNALS, Feedback
from .geometry import load_room
from .pipeline import AudioPipeline, Pipeline

log = logging.getLogger("kinectservice")


def room_for_source(cfg, src):
    """Simulator: die Lage aus der Szene; sonst data/raum.yaml (Kapitel 7)."""
    scene = getattr(src, "scene", None)
    if scene is not None:
        return scene.camera()
    r = cfg["raum"]
    return load_room(repo_path(r["datei"]), r["hoehe"], r["neigung"])


def open_audio_for(args, cfg):
    """Tonquelle passend zur Bildquelle – oder None, wenn Ton aus ist."""
    a = cfg.get("audio", {}) or {}
    if not a.get("aktiv"):
        return None
    from .audio.source import AlsaAudio, SimAudio
    if getattr(args, "sim", None):
        return SimAudio(args.sim, fast=getattr(args, "schnell", False))
    if getattr(args, "hub", None) and args.hub.startswith("tcp://"):
        from .hub.client import HubAudio
        return HubAudio(args.hub)
    if getattr(args, "replay", None):
        return None
    try:
        return AlsaAudio(a.get("geraet", "Kinect"))
    except Exception as exc:                     # noqa: BLE001
        log.warning("Ton aus: %s", exc)
        return None


class KinectService:
    def __init__(self, cfg, src, audio=None, on_events: Optional[Callable[[List[Event]], None]] = None):
        self.cfg, self.src, self.audio = cfg, src, audio
        cfg = dict(cfg)
        cfg["_sim"] = getattr(src, "scene", None) is not None
        self.room = room_for_source(cfg, src)
        self.pipeline = Pipeline(cfg, self.room, src.intrinsics)
        self.audio_pipeline = AudioPipeline(cfg, getattr(audio, "script", None)) if audio else None
        self.on_events = on_events or (lambda ev: None)
        self.feedback = Feedback(src.set_led)
        self.paused = False
        self._cmds: "queue.Queue" = queue.Queue()
        self._audio_events: "queue.Queue" = queue.Queue()
        self._pending: List[Event] = []
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.frames = 0
        self._t = 0.0

    # --- Befehle von außen (threadsicher) -------------------------------------------------
    def signal(self, name):            # von MQTT, REST-Rückkanal, Executor ...
        if name in SIGNALS:
            self._cmds.put(("signal", name))

    def pause(self, on):
        self._cmds.put(("pause", bool(on)))

    def tilt(self, deg):
        self._cmds.put(("tilt", float(deg)))

    def _apply(self, kind, value):
        if kind == "signal":
            if not self.paused:
                self.feedback.signal(value)
        elif kind == "tilt":
            self.src.set_tilt(value)
        elif kind == "pause" and value != self.paused:
            self.paused = value
            if value:
                self.feedback.signal("off")
                log.info("Auswertung pausiert (Privatsphäre)")
            else:
                self.feedback.signal("idle")
                log.info("Auswertung läuft wieder")
            self.on_events([Event("pause", "on" if value else "off", None, self._t, "service")])

    # --- Ton -------------------------------------------------------------------------------
    def _audio_loop(self):
        try:
            for ch in self.audio.chunks():
                if self._stop.is_set():
                    break
                if self.paused:
                    continue
                for e in self.audio_pipeline.process(ch):
                    self._audio_events.put(e)
        except Exception as exc:                 # noqa: BLE001
            log.warning("Ton beendet: %s", exc)

    def _audio_due(self, t, flush=False) -> List[Event]:
        while True:
            try:
                self._pending.append(self._audio_events.get_nowait())
            except queue.Empty:
                break
        realtime = getattr(self.src, "realtime", True)
        due = [e for e in self._pending if flush or realtime or e.t <= t + 1e-6]
        self._pending = [e for e in self._pending if e not in due]
        return sorted(due, key=lambda e: e.t)

    # --- Hauptschleife ---------------------------------------------------------------------
    def run(self):
        self.feedback.signal("idle")
        if self.audio:
            threading.Thread(target=self._audio_loop, name="ton", daemon=True).start()
        t = 0.0
        for b in self.src.bundles():
            if self._stop.is_set():
                break
            while True:                                # Befehle von außen
                try:
                    self._apply(*self._cmds.get_nowait())
                except queue.Empty:
                    break
            t = self._t = b.t
            self.frames += 1
            events = [] if self.paused else self.pipeline.process(b)   # Bild auswerten
            events = sorted(events + self._audio_due(b.t), key=lambda e: e.t)
            if events:
                self.on_events(events)
            self.feedback.tick()                       # kurze LED-Signale beenden
        rest = self._audio_due(t, flush=True)
        if rest:
            self.on_events(rest)

    def start(self):
        self._thread = threading.Thread(target=self.run, name="kinect", daemon=True)
        self._thread.start()
        return self

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    def stop(self):
        self._stop.set()
