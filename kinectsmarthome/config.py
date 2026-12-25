"""config/config.yaml laden – mit Grundwerten für alles, was fehlt (Kapitel 3 und 18)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "config" / "config.yaml"

DEFAULTS: Dict[str, Any] = {
    "kinect": {"name": "wohnzimmer", "index": 0, "video": "rgb", "registriert": True},
    "raum": {"datei": "data/raum.yaml", "hoehe": 1.0, "neigung": 0.0},
    "hintergrund": {"datei": "data/hintergrund.npy", "bilder": 30},
    "skelett": {"model": "models/pose_landmarker_lite.task", "num_poses": 1,
                "alle_n_bilder": 1, "min_cutoff": 1.5, "beta": 0.3},
    "haende": {"aktiv": False, "gespiegelt": False},
    "gesten": {"aktiv": True},
    "audio": {"aktiv": False, "geraet": "Kinect", "rate": 16000, "kanaele": 4,
              "mic_x": [-0.113, 0.036, 0.076, 0.113]},
    "hub": {"adresse": "tcp://127.0.0.1:5555", "befehle": "tcp://127.0.0.1:5556",
            "shm": "kinect_depth"},
    "mqtt": {"host": "localhost", "port": 1883, "benutzer": "", "passwort": "",
             "praefix": "kinect"},
    "openhab": {"url": "http://localhost:8080", "token": ""},
    "hotspots": {},
    "profile": "",
}


def merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None) -> Dict[str, Any]:
    """Konfiguration laden; ohne Datei gelten die Grundwerte.

    Das openHAB-Token darf auch aus der Umgebungsvariable OPENHAB_TOKEN kommen."""
    p = Path(path) if path else DEFAULT_PATH
    data = {}
    if p.exists():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    cfg = merge(DEFAULTS, data)
    cfg["_path"] = str(p) if p.exists() else ""
    if os.environ.get("OPENHAB_TOKEN") and not cfg["openhab"].get("token"):
        cfg["openhab"]["token"] = os.environ["OPENHAB_TOKEN"]
    if os.environ.get("OPENHAB_URL") and not data.get("openhab", {}).get("url"):
        cfg["openhab"]["url"] = os.environ["OPENHAB_URL"]
    return cfg


def repo_path(rel) -> Path:
    """Relativer Pfad aus der Konfiguration -> absoluter Pfad im Repository."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p
