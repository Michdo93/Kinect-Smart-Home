"""Ereignisprofil prüfen: Gibt es jedes Item, passt der Befehl zum Typ, sind alle
Platzhalter aufgelöst – und kommt das Ereignis in der Konfiguration vor? (Kapitel 20)"""

import argparse
import os
import re
import sys
from pathlib import Path

from kinectsmarthome.config import load_config, repo_path
from kinectsmarthome.events import Event
from kinectsmarthome.profile import Profile

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = {"level": 50, "end": 50, "count": 3, "enter": 120, "hold": 120}
PLAYER = {"PLAY", "PAUSE", "NEXT", "PREVIOUS", "REWIND", "FASTFORWARD"}
BUILTIN = {"haltung", "personen", "wischen", "druecken", "kreis", "dimmen", "klatschen",
           "klopfen", "laut", "sprache", "finger", "pinch", "pause", "kniebeuge", "arme_heben",
           "bewegung"}


def items_from_files(directory):
    sys.path.insert(0, str(ROOT / "00-virtuelle-geraete"))
    from mini_openhab import parse_items
    items = {}
    for p in sorted(Path(directory).glob("**/*.items")):
        items.update(parse_items(p.read_text(encoding="utf-8")))
    return items


def items_from_openhab(url, token):
    from openhab import Items, OpenHABClient
    data = Items(OpenHABClient(url=url, token=token or None)).getItems()
    if isinstance(data, dict):
        raise SystemExit(f"openHAB nicht erreichbar: {data.get('error', data)}")
    return {i["name"]: i for i in data}


def fits(item_type, kind, value):
    t = item_type.split(":")[0]
    if kind == "toggle":
        return t == "Switch"
    if t == "String":
        return True
    if t == "Switch":
        return value in ("ON", "OFF")
    if t in ("Dimmer", "Rollershutter"):
        return value in ("INCREASE", "DECREASE", "ON", "OFF", "UP", "DOWN", "STOP") or \
            bool(re.fullmatch(r"\d+(\.\d+)?", value))
    if t == "Player":
        return value in PLAYER
    if t == "Number":
        return bool(re.fullmatch(r"-?\d+(\.\d+)?", value))
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profil", nargs="?", help="Profil (Standard: profile aus config.yaml)")
    p.add_argument("--items", help="Ordner mit .items-Dateien statt openHAB")
    p.add_argument("--url", help="openHAB-Adresse (Standard: config.yaml)")
    p.add_argument("--config")
    args = p.parse_args()
    cfg = load_config(args.config or os.environ.get("KINECT_CONFIG"))
    path = repo_path(args.profil or cfg.get("profile") or "20-rest/profile/wohnzimmer.yaml")
    profile = Profile.load(path)
    if args.items:
        items = items_from_files(args.items)
    else:
        oh = cfg["openhab"]
        items = items_from_openhab(args.url or oh.get("url"), oh.get("token"))
    known = BUILTIN | {h["name"] for h in cfg.get("hotspots") or []} | \
        set((cfg.get("dtw") or {}).get("gesten") or [])
    errors = warnings = checked = 0
    for key, specs in profile.actions.items():
        name, _, rest = key.partition(":")
        kind, _, val = rest.partition("=")
        e = Event(name, kind if kind != "*" else "right", val or EXAMPLE.get(kind, "1"))
        if name not in known:
            warnings += 1
            print(f"WARNUNG  {key}: „{name}“ kommt in der Konfiguration nicht vor")
        for spec in specs:
            for op in profile._run(spec, e):
                if op.kind == "feedback":
                    continue
                checked += 1
                if "{" in op.item or "{" in op.value:
                    errors += 1
                    print(f"FEHLER   {key}: Platzhalter nicht aufgelöst: {op.item} {op.value}")
                    continue
                it = items.get(op.item)
                if it is None:
                    errors += 1
                    print(f"FEHLER   {key}: Item {op.item} gibt es nicht")
                elif op.kind != "update" and not fits(it["type"], op.kind, op.value):
                    errors += 1
                    print(f"FEHLER   {key}: {op.kind} {op.value!r} passt nicht zu {it['type']} {op.item}")
    for item in profile.watch:
        checked += 1
        if item not in items:
            errors += 1
            print(f"FEHLER   watch: Item {item} gibt es nicht")
    print(f"{profile.name}: {checked} Ziele geprüft, {errors} Fehler, {warnings} Warnungen")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
