"""Farbbild und Tiefenbild nebeneinander; Taste s speichert, q beendet (Kapitel 4)."""

from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.depth import colorize

OUT = Path(__file__).resolve().parents[1] / "output"


def save(rgb, depth):
    OUT.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT / "farbe.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(OUT / "tiefe.png"), colorize(depth))
    np.save(OUT / "tiefe.npy", depth)
    print("gespeichert in output/: farbe.png, tiefe.png, tiefe.npy")


def main():
    p = cli.parser(__doc__)
    p.add_argument("--speichern", action="store_true",
                   help="das letzte Bild am Ende speichern (ohne Fenster nützlich)")
    args = p.parse_args()
    rgb = depth = None
    with cli.open_source(args) as src:
        for n, b in enumerate(src.bundles(), 1):
            depth = b.depth.data
            rgb = b.video.data
            both = np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), colorize(depth)])
            if n % 30 == 1:
                valid = depth[depth > 0]
                print(f"Bild {b.depth.seq:5d}: Mitte {depth[240, 320]:5d} mm, gültig "
                      f"{100 * valid.size / depth.size:4.1f} %, Bereich {valid.min()}–{valid.max()} mm")
            key = cli.show("Kinect: Farbe | Tiefe", both, args)
            if key == ord("s"):
                save(rgb, depth)
            elif key == ord("q"):
                break
    cli.close_windows(args)
    if rgb is not None and (args.speichern or args.ohne_fenster or not cli.has_display()):
        save(rgb, depth)


if __name__ == "__main__":
    main()
