"""Bewegungen mit den gespeicherten Vorlagen vergleichen (Dynamic Time Warping, Kapitel 10)."""

import importlib.util
from pathlib import Path

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.dtw import DtwRecognizer, load_templates
from kinectsmarthome.skeleton import SkeletonTracker

_spec = importlib.util.spec_from_file_location(
    "skelett", Path(__file__).resolve().parents[1] / "09-skelett" / "skelett.py")
skelett = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(skelett)


def main():
    p = cli.parser(__doc__)
    p.add_argument("--schwelle", type=float, default=0.08)
    args = p.parse_args()
    cfg = load_config(args.config)
    templates = load_templates()
    if not templates:
        raise SystemExit("Keine Vorlagen in data/gesten/ – erst dtw_aufnehmen.py")
    print("Vorlagen: " + ", ".join(f"{k} ({len(v)})" for k, v in sorted(templates.items())))
    rec = DtwRecognizer(templates, args.schwelle)
    with cli.open_source(args) as src:
        tracker = SkeletonTracker(skelett.room_for(args, cfg, src), cfg, src.intrinsics)
        for b in src.bundles():
            for e in rec.update(tracker.update(b), b.t):
                d, dur = e.value, e.extra["dauer"]
                if e.kind == "erkannt":
                    print(f"t={e.t:5.2f} s  erkannt: {e.name:<10} (Abstand {d:.3f}, {dur:.1f} s)")
                else:
                    print(f"t={e.t:5.2f} s  unbekannte Bewegung (bester Abstand {d:.3f}, {dur:.1f} s)")


if __name__ == "__main__":
    main()
