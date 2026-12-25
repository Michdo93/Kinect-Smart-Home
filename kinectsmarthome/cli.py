"""Gemeinsame Kommandozeile aller Beispiele: Quelle wählen, Fenster zeigen (Kapitel 4)."""

from __future__ import annotations

import argparse
import os
import sys

from .config import load_config

SOURCE_HELP = """Quelle:
  --sim wohnzimmer             Simulator mit einer Szene aus sim/szenen/
  --replay data/aufnahme.npz   eine Aufnahme abspielen
  --hub tcp://pi:5555          Bilder vom Kinect-Hub (Kapitel 15)
  (nichts)                     die echte Kinect über libfreenect
"""


def parser(description, video=True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, epilog=SOURCE_HELP,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_args(p, video)
    return p


def add_source_args(p, video=True):
    g = p.add_argument_group("Quelle")
    g.add_argument("--sim", metavar="SZENE", help="Simulator mit Szene aus sim/szenen/")
    g.add_argument("--replay", metavar="DATEI", help="Aufnahme (.npz) abspielen")
    g.add_argument("--hub", metavar="ADRESSE",
                   help="Kinect-Hub, z. B. tcp://pi:5555 oder shm://kinect_depth")
    g.add_argument("--schnell", action="store_true",
                   help="Simulator/Aufnahme so schnell wie möglich statt in Echtzeit")
    g.add_argument("--ohne-fenster", action="store_true", help="kein Fenster öffnen")
    g.add_argument("--config", metavar="DATEI", help="Konfiguration (config/config.yaml)")
    if video:
        g.add_argument("--ir", action="store_true", help="IR-Bild statt Farbbild")
    return g


def open_source(args, video=None, **kw):
    """Quelle nach den Argumenten öffnen (Kontextmanager)."""
    kind = video or ("ir" if getattr(args, "ir", False) else "rgb")
    if args.sim:
        from .sources.sim_source import SimSource
        return SimSource(args.sim, fast=args.schnell, video=kind, **kw)
    if args.replay:
        from .sources.replay import ReplaySource
        return ReplaySource(args.replay, fast=args.schnell)
    if args.hub:
        from .sources.hub_source import HubSource
        return HubSource(args.hub)
    try:
        from .sources.freenect_source import FreenectSource
    except ImportError:
        sys.exit("freenect ist nicht installiert – 03-installation/freenect_bauen.sh, "
                 "oder --sim wohnzimmer für den Simulator.")
    cfg = load_config(getattr(args, "config", None))
    return FreenectSource(cfg["kinect"].get("index", 0), kind,
                          cfg["kinect"].get("registriert", True))


def has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
                or sys.platform.startswith("win") or sys.platform == "darwin")


def show(title, img, args, wait_ms=1):
    """Bild zeigen; liefert die gedrückte Taste (-1 = keine) oder ord('q') zum Beenden."""
    if getattr(args, "ohne_fenster", False) or not has_display():
        return -1
    import cv2
    cv2.imshow(title, img)
    key = cv2.waitKey(wait_ms) & 0xFF
    if key == 27:
        key = ord("q")
    return key if key != 255 else -1


def close_windows(args=None):
    if args is not None and (getattr(args, "ohne_fenster", False) or not has_display()):
        return
    try:
        import cv2
        cv2.destroyAllWindows()
    except Exception:                          # noqa: BLE001
        pass
