"""Skelett als Grundriss und Ansicht von vorn, in Metern; im Simulator mit Wahrheit (Kapitel 9)."""

import importlib.util
from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.joints import BONES, J, NAMES
from kinectsmarthome.skeleton import TRACKED, SkeletonTracker

OUT = Path(__file__).resolve().parents[1] / "output"
_spec = importlib.util.spec_from_file_location("skelett", Path(__file__).with_name("skelett.py"))
skelett = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(skelett)


def panel(title, proj, skels, truth, rng_a, rng_b, size=(420, 420)):
    """proj: Raumpunkt -> (a, b) in Metern; zeichnet Raster, Wahrheit grau, Skelett grün."""
    w, h = size
    img = np.full((h, w, 3), 255, np.uint8)

    def px(p):
        a, b = proj(p)
        return (int((a - rng_a[0]) / (rng_a[1] - rng_a[0]) * (w - 40) + 20),
                int(h - 20 - (b - rng_b[0]) / (rng_b[1] - rng_b[0]) * (h - 40)))

    for a in np.arange(np.ceil(rng_a[0]), rng_a[1] + 1e-6, 0.5):
        x = int((a - rng_a[0]) / (rng_a[1] - rng_a[0]) * (w - 40) + 20)
        cv2.line(img, (x, 20), (x, h - 20), (235, 235, 235), 1)
    for b in np.arange(np.ceil(rng_b[0]), rng_b[1] + 1e-6, 0.5):
        y = int(h - 20 - (b - rng_b[0]) / (rng_b[1] - rng_b[0]) * (h - 40))
        cv2.line(img, (20, y), (w - 20, y), (235, 235, 235), 1)
    for P, col, states in ([(t, (160, 160, 160), None) for t in truth] +
                           [(s.room, (0, 170, 0), s.states) for s in skels]):
        for a, b in BONES:
            cv2.line(img, px(P[a]), px(P[b]), col, 2, cv2.LINE_AA)
        for j in range(len(P)):
            c = col if states is None or states[j] == TRACKED else (0, 200, 255)
            cv2.circle(img, px(P[j]), 3, c, -1, cv2.LINE_AA)
    cv2.putText(img, title, (24, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main():
    p = cli.parser(__doc__)
    p.add_argument("--zeit", type=float, default=5.0, help="Skelett zu dieser Zeit zeigen")
    args = p.parse_args()
    args.schnell = True if args.sim else args.schnell
    cfg = load_config(args.config)
    sks, b = [], None
    with cli.open_source(args) as src:
        tracker = SkeletonTracker(skelett.room_for(args, cfg, src), cfg, src.intrinsics)
        for b in src.bundles():
            sks = tracker.update(b)
            if b.t >= args.zeit - 1e-6:
                break
    truth = list(b.truth.get("joints", {}).values())
    if truth and sks:
        T = truth[0]
        err = np.linalg.norm(sks[0].room - T, axis=1)
        j = int(np.argmax(err))
        print(f"Abweichung zur Wahrheit: Median {100 * np.median(err):.1f} cm, "
              f"größte {100 * err[j]:.1f} cm ({NAMES[j]})")
    for sk in sks:
        x, z = sk.position
        print(f"#{sk.id}: Kopf {sk[J.HEAD][1]:.2f} m, Füße {sk[J.FOOT_LEFT][1]:.2f}/"
              f"{sk[J.FOOT_RIGHT][1]:.2f} m, Hüfte bei x={x:+.2f} z={z:.2f}")
    if not sks:
        print("kein Skelett gefunden")
        return
    cx, cz = sks[0].position
    top = panel("Grundriss (x, z)", lambda q: (q[0], q[2]), sks, truth,
                (cx - 1.2, cx + 1.2), (cz - 1.2, cz + 1.2))
    front = panel("Ansicht von der Kinect (x, y)", lambda q: (q[0], q[1]), sks, truth,
                  (cx - 1.2, cx + 1.2), (-0.1, 2.3))
    OUT.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT / "skelett_3d.png"), np.hstack([top, front]))
    print("gespeichert: output/skelett_3d.png")


if __name__ == "__main__":
    main()
