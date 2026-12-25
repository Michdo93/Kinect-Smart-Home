"""Was ausgewertet wird – nach config.yaml (Kapitel 18).

Bild: Hotspots (nur Tiefe), Skelett (nur wenn ein Modul es braucht), Personenzahl,
Haltung, Gesten, eigene Gesten (DTW), Übungen, Hände.
Ton: Klatschen/Klopfen, laute Ereignisse, Richtung, Sprache.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional

import numpy as np

from .camera import KINECT_V1
from .config import repo_path
from .events import Event
from .hotspots import HotspotDetector

log = logging.getLogger("pipeline")


def _enabled(section, default=False):
    if isinstance(section, dict):
        return bool(section.get("aktiv", default))
    return bool(section) if section is not None else default


class Pipeline:
    def __init__(self, cfg, room, intr=KINECT_V1, learn_frames=15):
        self.cfg, self.room, self.intr = cfg, room, intr
        self.timings: Dict[str, List[float]] = defaultdict(list)
        self.hotspots = HotspotDetector.from_config(cfg, room, intr) if cfg.get("hotspots") else None
        self._learn: Optional[list] = None
        if self.hotspots:
            path = repo_path(cfg.get("hotspots_grund", "data/hotspots_grund.yaml"))
            if cfg.get("_sim") or not self.hotspots.load_baseline(path):
                self._learn = []
                self.learn_frames = learn_frames
            else:
                log.info("Hotspot-Grundwerte aus %s: %s", path.name, self.hotspots.baseline_dict())
        g = cfg.get("gesten", {}) or {}
        self.gestures = None
        if _enabled(g, True) and g.get("aktiv", True) not in (False, None, []):
            from .gestures import GestureRecognizer
            active = g.get("aktiv") if isinstance(g.get("aktiv"), list) else None
            hand = g.get("hand")
            self.gestures = GestureRecognizer(active, (hand,) if hand else ("right", "left"),
                                              bool(g.get("wischen_vertikal", False)))
        self.posture = None
        if _enabled(cfg.get("haltung"), True):
            from .posture import PostureTracker
            self.posture = PostureTracker()
        self.dtw = None
        d = cfg.get("dtw") or {}
        if d.get("gesten"):
            from .dtw import DtwRecognizer, load_templates
            tpl = load_templates(repo_path(d.get("ordner", "data/gesten")), d.get("gesten"))
            self.dtw = DtwRecognizer(tpl, float(d.get("max_abstand", 0.08)), g.get("hand", "right"))
        self.exercises = []
        u = cfg.get("uebungen") or {}
        if u.get("aktiv"):
            from .exercise import EXERCISES, RepCounter
            self.exercises = [RepCounter(EXERCISES[n], u.get("ziel")) for n in u["aktiv"]]
        self.hands = None
        if _enabled(cfg.get("haende")):
            from .hands import HandBuilder, HandGestures
            self.hands = (HandBuilder(room, intr), HandGestures())
            self._hand_est = None
        self.needs_skeleton = bool(self.gestures or self.posture or self.dtw or self.exercises
                                   or self.hands or cfg.get("personen", True))
        self.tracker = None
        if self.needs_skeleton:
            from .skeleton import SkeletonTracker
            self.tracker = SkeletonTracker(room, cfg, intr)
        self._persons = 0
        self._persons_cand = (0, None)
        self.skeletons = []

    def _timed(self, name, fn, *a):
        t0 = time.perf_counter()
        r = fn(*a)
        self.timings[name].append(time.perf_counter() - t0)
        return r

    def _count_persons(self, n, t) -> List[Event]:
        cand, since = self._persons_cand
        if n != cand:
            self._persons_cand = (n, t)
            return []
        if n != self._persons and t - since >= 0.5 - 1e-6:
            self._persons = n
            return [Event("personen", "count", n, t, "persons")]
        return []

    def process(self, b) -> List[Event]:
        t = b.t
        out: List[Event] = []
        depth = b.depth.data
        if self.hotspots:
            if self._learn is not None:
                self._learn.append(depth)
                if len(self._learn) >= self.learn_frames:
                    base = self.hotspots.learn(self._learn)
                    self._learn = None
                    log.info("Hotspot-Grundwerte: %s", base)
            else:
                out += self._timed("hotspots", self.hotspots.process, depth, t)
        if self.tracker is not None:
            sks = self._timed("skelett", self.tracker.update, b)
            self.skeletons = sks
            out += self._count_persons(len(sks), t)
            if self.posture:
                out += self.posture.update(sks, t)
            if self.gestures:
                out += self._timed("gesten", self.gestures.update, sks, t)
            if self.dtw:
                out += self.dtw.update(sks, t)
            for rc in self.exercises:
                out += rc.process(sks, t)
            if self.hands:
                from .hands import make_hand_estimator
                if self._hand_est is None:
                    self._hand_est = make_hand_estimator(b, self.cfg, self.intr)
                builder, hg = self.hands
                hs = [builder.build(lm, depth, t) for lm in self._hand_est.estimate(b)]
                out += hg.update(hs, t)
        return out


class AudioPipeline:
    """Ton-Auswertung; läuft im Ton-Thread des Dienstes."""

    def __init__(self, cfg, script=None):
        from .audio.clap import ClapDetector, LoudDetector
        from .audio.doa import DoaEstimator
        a = cfg.get("audio", {}) or {}
        self.clap = ClapDetector() if a.get("klatschen", True) else None
        self.loud = LoudDetector(float(a["laut_db"])) if a.get("laut_db") is not None else None
        self.doa = DoaEstimator() if a.get("richtung", True) else None
        self.speech = None
        sp = a.get("sprache") or {}
        if sp.get("befehle"):
            from .audio.speech import CommandRecognizer, ScriptedRecognizer
            if script is not None:
                self.speech = ScriptedRecognizer(script, sp["befehle"], sp.get("weckwort"))
            else:
                self.speech = CommandRecognizer(repo_path(sp.get("modell",
                                                "models/vosk-model-small-de-0.15")),
                                                sp["befehle"], sp.get("weckwort"))
        self._hist = deque(maxlen=8)
        self._raw = deque(maxlen=24)          # gut 1,5 s Ton für die Richtung von Knallen
        self._waiting: List[Event] = []
        self.direction = None

    def process(self, chunk) -> List[Event]:
        from .audio.features import level_dbfs
        x = chunk.as_float().astype(np.float64)
        mono = x.mean(axis=1)
        self._raw.append((chunk.t, x))
        out = []
        if self.clap:
            self._waiting += self.clap.process(mono, chunk.t) + self.clap.flush(chunk.t)
            still = []
            for e in self._waiting:                 # Richtung braucht 2048 Werte ab dem Knall
                if not self.doa or chunk.t + chunk.duration >= e.t + 2048 / 16000 + 0.01:
                    out.append(self._with_direction(e))
                else:
                    still.append(e)
            self._waiting = still
        if self.loud:
            out += self.loud.process(mono, chunk.t)
        if self.doa:
            self._hist.append(x)
            seg = np.concatenate(self._hist)
            if len(self._hist) == self._hist.maxlen and level_dbfs(seg.mean(axis=1)) > -42:
                self.direction, _ = self.doa.estimate(seg)
        if self.speech:
            for e in self.speech.feed(mono, chunk.t + chunk.duration):
                if self.direction is not None:
                    e.extra["richtung"] = round(self.direction)
                out.append(e)
        return out

    def _with_direction(self, e):
        if not self.doa:
            return e
        from .audio import RATE
        if not self._raw:
            return e
        t0 = self._raw[0][0]
        sig = np.concatenate([x for _, x in self._raw])
        a = int((e.t - 0.005 - t0) * RATE)
        if 0 <= a and a + 2048 <= len(sig):
            ang, q = self.doa.estimate(sig[a:a + 2048])
            e.extra["richtung"] = round(ang)
        return e
