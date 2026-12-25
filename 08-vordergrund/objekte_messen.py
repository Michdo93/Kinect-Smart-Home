"""Vordergrund finden, Blobs vermessen und auf den Grundriss setzen (Kapitel 8)."""

from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config, repo_path
from kinectsmarthome.depth import colorize
from kinectsmarthome.foreground import Background, clean_mask, find_blobs, overlay
from kinectsmarthome.geometry import load_room

OUT = Path(__file__).resolve().parents[1] / "output"


def main():
    p = cli.parser(__doc__)
    p.add_argument("--lernen", type=int, default=15, help="Bilder für den Hintergrund")
    p.add_argument("--alle", type=float, default=1.0, help="Ausgabe alle … Sekunden")
    p.add_argument("--bild", type=float, metavar="ZEIT",
                   help="zu dieser Zeit output/vordergrund.png speichern")
    args = p.parse_args()
    cfg = load_config(args.config)
    room = load_room(repo_path(cfg["raum"]["datei"]), cfg["raum"]["hoehe"],
                     cfg["raum"]["neigung"])
    learn, bg, next_t = [], None, None
    with cli.open_source(args) as src:
        for b in src.bundles():
            depth = b.depth.data
            if bg is None:
                learn.append(depth)
                if len(learn) >= args.lernen:
                    bg = Background.learn(learn)
                    print(f"Hintergrund gelernt ({len(learn)} Bilder)")
                    next_t = b.t + args.alle / 2
                continue
            mask = clean_mask(bg.mask(depth))
            blobs = find_blobs(mask, depth, room, src.intrinsics)
            if b.t >= next_t - 1e-6:
                next_t += args.alle
                persons = sum(bl.is_person for bl in blobs)
                print(f"t={b.t:4.1f} s  {len(blobs)} Objekt(e), davon {persons} Person(en)")
                for bl in blobs:
                    w, h, _ = bl.size
                    print(f"     {bl.pixels:5d} px  {bl.distance_m:.2f} m entfernt  "
                          f"Höhe {bl.top:.2f} m  Breite {w:.2f} m  "
                          f"steht bei x={bl.foot[0]:+.2f} z={bl.foot[1]:.2f}")
            img = np.hstack([cv2.cvtColor(b.video.data, cv2.COLOR_RGB2BGR),
                             overlay(colorize(depth), mask, blobs)])
            if args.bild is not None and abs(b.t - args.bild) < 0.5 / src.fps:
                OUT.mkdir(exist_ok=True)
                cv2.imwrite(str(OUT / "vordergrund.png"), img)
            if cli.show("Vordergrund", img, args) == ord("q"):
                break
    cli.close_windows(args)


if __name__ == "__main__":
    main()
