"""Szenen des Simulators laden (sim/szenen/*.yaml, Kapitel 2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from ..geometry import RoomTransform
from .body import Person

SCENE_DIR = Path(__file__).resolve().parents[2] / "sim" / "szenen"

WALL = (205, 200, 190)
FLOOR = (150, 118, 88)
CEILING = (232, 232, 228)


@dataclass
class Box:
    name: str
    lo: np.ndarray
    hi: np.ndarray
    color: tuple = (160, 160, 160)
    ir: bool = True             # False: schluckt das IR-Muster -> keine Tiefe


@dataclass
class Sound:
    t: float
    kind: str                   # klatschen | klopfen | sprache | fernseher | musik | ton
    pos: tuple = (0.0, 1.2, 2.0)
    dauer: float = 0.0
    gain: float = 1.0           # lautstaerke
    text: str = ""

    @property
    def azimuth_deg(self) -> float:
        """Richtung aus Sicht der Kinect: 0° geradeaus, + rechts."""
        import math
        return math.degrees(math.atan2(self.pos[0], self.pos[2]))


@dataclass
class Projector:
    hoehe: float = 1.9
    x: float = 0.0
    z: float = 1.2
    flaeche: tuple = ()         # (x0, z0, x1, z1) Projektionsfläche auf dem Tisch
    tisch_hoehe: float = 0.75


@dataclass
class Scene:
    name: str
    duration: float
    cam_height: float
    cam_tilt: float
    cam_roll: float
    room: Dict[str, float]
    boxes: List[Box]
    persons: List[Person]
    sounds: List[Sound] = field(default_factory=list)
    projector: Optional[Projector] = None
    fps: float = 30.0
    key: str = ""
    raw: Dict = field(default_factory=dict)

    def camera(self, tilt_deg=None) -> RoomTransform:
        tilt = self.cam_tilt if tilt_deg is None else tilt_deg
        return RoomTransform.from_tilt(self.cam_height, tilt, self.cam_roll)


def scene_path(name) -> Path:
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    q = SCENE_DIR / f"{name}.yaml"
    if q.exists():
        return q
    have = ", ".join(sorted(x.stem for x in SCENE_DIR.glob("*.yaml")))
    raise FileNotFoundError(f"Szene {name!r} nicht gefunden (vorhanden: {have})")


def load_scene(name) -> Scene:
    path = scene_path(name)
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    cam = d.get("kamera", {})
    room = {"links": -2.5, "rechts": 2.5, "tiefe": 5.0, "hoehe": 2.6}
    room.update(d.get("raum", {}))
    boxes = []
    for m in d.get("moebel", []) or []:
        boxes.append(Box(m.get("name", "moebel"), np.array(m["von"], float),
                         np.array(m["bis"], float), tuple(m.get("farbe", (160, 160, 160))),
                         bool(m.get("ir", True))))
    persons = [Person.from_dict(p) for p in d.get("personen", []) or []]
    sounds = []
    for g in d.get("geraeusche", []) or []:
        sounds.append(Sound(float(g.get("t", 0.0)), g.get("typ", "klatschen"),
                            tuple(float(v) for v in g.get("ort", (0.0, 1.2, 2.0))),
                            float(g.get("dauer", 0.0)), float(g.get("lautstaerke", 1.0)),
                            g.get("text", "")))
    proj = None
    if "projektor" in d:
        p = d["projektor"]
        proj = Projector(float(p.get("hoehe", 1.9)), float(p.get("x", 0.0)),
                         float(p.get("z", 1.2)), tuple(p.get("flaeche", ())),
                         float(p.get("tisch_hoehe", 0.75)))
    return Scene(d.get("name", path.stem), float(d.get("dauer", 10.0)),
                 float(cam.get("hoehe", 1.0)), float(cam.get("neigung", 0.0)),
                 float(cam.get("schraeglage", 0.0)), room, boxes, persons, sounds, proj,
                 float(d.get("fps", 30.0)), path.stem, d)
