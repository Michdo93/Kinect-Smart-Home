"""Hände anzeigen und auswerten: Finger zählen, Pinch, Lage im Raum (Kapitel 10)."""

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config, repo_path
from kinectsmarthome.geometry import load_room
from kinectsmarthome.hands import HandBuilder, HandGestures, make_hand_estimator


def main():
    p = cli.parser(__doc__)
    p.add_argument("--alle", type=float, default=3.0, help="Zustand alle … Sekunden ausgeben")
    p.add_argument("--vergleich", action="store_true",
                   help="Simulator: Tiefe und Größe als Entfernung mit der Wahrheit vergleichen")
    args = p.parse_args()
    cfg = load_config(args.config)
    est, gest = None, HandGestures()
    err = {"tiefe": [], "groesse": []}
    next_t = None
    with cli.open_source(args) as src:
        room = src.scene.camera() if args.sim else load_room(
            repo_path(cfg["raum"]["datei"]), cfg["raum"]["hoehe"], cfg["raum"]["neigung"])
        builder = HandBuilder(room, src.intrinsics)
        for b in src.bundles():
            est = est or make_hand_estimator(b, cfg, src.intrinsics)
            lms = est.estimate(b)
            hands = [builder.build(lm, b.depth.data, b.t) for lm in lms]
            if hands and next_t is None:
                next_t = b.t
            if next_t is not None and b.t >= next_t - 1e-6 and hands:
                next_t += args.alle
                for h in hands:
                    x, y, z = h.palm
                    names = ", ".join(h.fingers) or "keiner"
                    print(f"t={b.t:5.2f} s  Hand {h.label} bei x={x:+.2f} y={y:.2f} z={z:.2f} m "
                          f"({h.source})  Finger {h.count} [{names}]  Daumen–Zeige "
                          f"{h.pinch_mm:3.0f} mm")
            for e in gest.update(hands, b.t):
                unit = " mm" if e.name == "pinch" else ""
                print(f"t={e.t:5.2f} s  {e.label()}{unit}  ({e.extra['hand']})")
            if args.vergleich and "hands" in b.truth:
                truth = {lab: P for hs in b.truth["hands"].values() for lab, P in hs.items()}
                for lm in lms:
                    if lm.label not in truth:
                        continue
                    for mode in ("tiefe", "groesse"):
                        h = builder.build(lm, b.depth.data, b.t, force_size=(mode == "groesse"))
                        if mode == "tiefe" and h.source != "tiefe":
                            continue
                        err[mode].append(float(np.median(
                            np.linalg.norm(h.room - truth[lm.label], axis=1))))
            img = cv2.cvtColor(b.video.data, cv2.COLOR_RGB2BGR)
            for lm in lms:
                for u, v in lm.px:
                    cv2.circle(img, (int(u), int(v)), 2, (0, 200, 255), -1)
            if cli.show("Hände", img, args) == ord("q"):
                break
    cli.close_windows(args)
    if args.vergleich:
        for mode, vals in err.items():
            if vals:
                print(f"Abweichung zur Wahrheit ({mode:<7}): Median {100 * np.median(vals):4.1f} cm, "
                      f"größte {100 * np.max(vals):4.1f} cm")


if __name__ == "__main__":
    main()
