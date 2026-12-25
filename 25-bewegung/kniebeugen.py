"""Kniebeugen zählen und den Kniewinkel aufzeichnen (Kapitel 25)."""

from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.exercise import EXERCISES, RepCounter
from kinectsmarthome.service import room_for_source
from kinectsmarthome.skeleton import SkeletonTracker

OUT = Path(__file__).resolve().parents[1] / "output"


def plot(values, counts, ex, path):
    w, h, m = 900, 300, 40
    img = np.full((h, w, 3), 255, np.uint8)
    t = np.array([v[0] for v in values])
    y = np.array([v[1] for v in values])
    lo, hi = 60.0, 185.0
    X = lambda tt: int(m + (tt - t[0]) / max(1e-6, t[-1] - t[0]) * (w - 2 * m))
    Y = lambda yy: int(h - m - (yy - lo) / (hi - lo) * (h - 2 * m))
    for thr, col in ((ex.low, (60, 60, 220)), (ex.high, (60, 160, 60))):
        cv2.line(img, (m, Y(thr)), (w - m, Y(thr)), col, 1, cv2.LINE_AA)
        cv2.putText(img, f"{thr:.0f}°", (4, Y(thr) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    pts = np.array([[X(a), Y(b)] for a, b in zip(t, y)], np.int32)
    cv2.polylines(img, [pts], False, (40, 40, 40), 2, cv2.LINE_AA)
    for tt, n in counts:
        cv2.circle(img, (X(tt), Y(ex.high)), 5, (60, 160, 60), -1, cv2.LINE_AA)
        cv2.putText(img, str(n), (X(tt) - 5, Y(ex.high) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (60, 160, 60), 1, cv2.LINE_AA)
    for s in range(0, int(t[-1]) + 1, 5):
        cv2.putText(img, f"{s} s", (X(s) - 8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def main():
    p = cli.parser(__doc__)
    p.add_argument("--uebung", default="kniebeuge", choices=sorted(EXERCISES))
    p.add_argument("--ziel", type=int, default=10)
    args = p.parse_args()
    cfg = load_config(args.config)
    ex = EXERCISES[args.uebung]
    rc = RepCounter(ex, args.ziel)
    counts = []
    with cli.open_source(args) as src:
        tr = SkeletonTracker(room_for_source(cfg, src), cfg, src.intrinsics)
        for b in src.bundles():
            for e in rc.process(tr.update(b), b.t):
                if e.kind == "count":
                    counts.append((e.t, e.value))
                    print(f"t={e.t:5.1f} s  {e.value:2d}. {e.name}")
                elif e.kind == "done":
                    print(f"t={e.t:5.1f} s  Ziel {e.value} erreicht!")
                elif e.kind == "reset":
                    print(f"t={e.t:5.1f} s  neue Serie")
    if rc.values:
        OUT.mkdir(exist_ok=True)
        plot(rc.values, counts, ex, OUT / "kniewinkel.png")
        print("gespeichert: output/kniewinkel.png")


if __name__ == "__main__":
    main()
