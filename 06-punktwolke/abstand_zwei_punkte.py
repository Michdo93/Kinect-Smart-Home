"""Abstand zwischen zwei Stellen im Bild – anklicken oder mit --pixel angeben (Kapitel 6)."""

import sys

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.depth import colorize


def depth_at(depth, u, v, r=2):
    """Median eines 5 × 5-Felds (nur gültige Pixel), in Metern."""
    patch = depth[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
    valid = patch[patch > 0]
    return float(np.median(valid)) / 1000.0 if valid.size else None


def main():
    p = cli.parser(__doc__)
    p.add_argument("--pixel", nargs=4, type=int, metavar=("U1", "V1", "U2", "V2"))
    args = p.parse_args()
    clicks = []
    if args.pixel:
        clicks = [tuple(args.pixel[:2]), tuple(args.pixel[2:])]
    with cli.open_source(args) as src:
        intr = src.intrinsics
        for b in src.bundles():
            depth = b.depth.data
            if len(clicks) == 2:
                break
            img = colorize(depth)
            for c in clicks:
                cv2.circle(img, c, 4, (255, 255, 255), -1)
            if cli.show("Zwei Stellen anklicken", img, args) == ord("q"):
                break
            if not cli.has_display() or args.ohne_fenster:
                sys.exit("Ohne Fenster bitte --pixel U1 V1 U2 V2 angeben.")
            if not getattr(main, "_cb", False):
                cv2.setMouseCallback("Zwei Stellen anklicken",
                                     lambda e, x, y, *_: clicks.append((x, y))
                                     if e == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2 else None)
                main._cb = True
    cli.close_windows(args)
    pts = []
    for i, (u, v) in enumerate(clicks, 1):
        z = depth_at(depth, u, v)
        if z is None:
            sys.exit(f"P{i} ({u}, {v}): keine gültige Tiefe")
        pt = intr.backproject(u, v, z)
        pts.append(pt)
        print(f"P{i} ({u}, {v}) -> ({pt[0]:+.3f}, {pt[1]:+.3f}, {pt[2]:.3f}) m")
    print(f"Abstand: {100 * np.linalg.norm(pts[0] - pts[1]):.1f} cm")


if __name__ == "__main__":
    main()
