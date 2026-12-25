"""Skelett anzeigen und einmal pro Sekunde Standort, Kopf- und Handhöhen ausgeben (Kapitel 9)."""

from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config, repo_path
from kinectsmarthome.depth import colorize
from kinectsmarthome.geometry import load_room
from kinectsmarthome.joints import J
from kinectsmarthome.skeleton import SkeletonTracker, draw

OUT = Path(__file__).resolve().parents[1] / "output"


def room_for(args, cfg, src):
    """Simulator: Lage aus der Szene; sonst data/raum.yaml (Kapitel 7)."""
    if args.sim:
        return src.scene.camera()
    return load_room(repo_path(cfg["raum"]["datei"]), cfg["raum"]["hoehe"],
                     cfg["raum"]["neigung"])


def main():
    p = cli.parser(__doc__)
    p.add_argument("--alle", type=float, default=1.0, help="Ausgabe alle … Sekunden")
    p.add_argument("--bild", type=float, metavar="ZEIT", help="output/skelett.png speichern")
    args = p.parse_args()
    cfg = load_config(args.config)
    n, next_t = 0, None
    with cli.open_source(args) as src:
        tracker = SkeletonTracker(room_for(args, cfg, src), cfg, src.intrinsics)
        for b in src.bundles():
            n += 1
            sks = tracker.update(b)
            next_t = b.t if next_t is None else next_t
            if b.t >= next_t - 1e-6:
                next_t += args.alle
                for sk in sks:
                    x, z = sk.position
                    print(f"t={b.t:4.1f} s  #{sk.id}  steht bei x={x:+.2f} z={z:.2f}  "
                          f"Kopf {sk[J.HEAD][1]:.2f} m  Hand re {sk[J.HAND_RIGHT][1]:.2f} m  "
                          f"li {sk[J.HAND_LEFT][1]:.2f} m  ({sk.tracked}/20 gemessen)")
            img = cv2.cvtColor(b.video.data, cv2.COLOR_RGB2BGR)
            for sk in sks:
                draw(img, sk, src.intrinsics)
            both = np.hstack([img, colorize(b.depth.data)])
            if args.bild is not None and abs(b.t - args.bild) < 0.5 / src.fps:
                OUT.mkdir(exist_ok=True)
                cv2.imwrite(str(OUT / "skelett.png"), both)
            if cli.show("Skelett", both, args) == ord("q"):
                break
    cli.close_windows(args)
    ms = 1000 * float(np.mean(tracker.times)) if tracker.times else 0.0
    what = "Simulator: ohne neuronales Netz" if args.sim else tracker.estimator.name
    print(f"{n} Bilder, Skelett im Mittel {ms:.1f} ms je Bild ({what})")


if __name__ == "__main__":
    main()
