"""Haltungen und eingebaute Gesten erkennen und als Ereignisse ausgeben (Kapitel 10)."""

import importlib.util
from pathlib import Path

import cv2

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.gestures import GestureRecognizer
from kinectsmarthome.posture import PostureTracker, classify
from kinectsmarthome.skeleton import SkeletonTracker, draw

_spec = importlib.util.spec_from_file_location(
    "skelett", Path(__file__).resolve().parents[1] / "09-skelett" / "skelett.py")
skelett = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(skelett)


def main():
    p = cli.parser(__doc__)
    p.add_argument("--merkmale", action="store_true", help="Merkmale einmal pro Sekunde zeigen")
    p.add_argument("--nur", nargs="+", metavar="GESTE", help="nur diese Gesten auswerten")
    p.add_argument("--level", action="store_true", help="auch dimmen:level ausgeben")
    args = p.parse_args()
    cfg = load_config(args.config)
    posture = PostureTracker()
    gestures = GestureRecognizer(args.nur, swipe_vertical=bool(
        cfg.get("gesten", {}).get("wischen_vertikal", False)))
    next_t = 0.0
    with cli.open_source(args) as src:
        tracker = SkeletonTracker(skelett.room_for(args, cfg, src), cfg, src.intrinsics)
        for b in src.bundles():
            sks = tracker.update(b)
            events = posture.update(sks, b.t) + gestures.update(sks, b.t)
            if args.merkmale and b.t >= next_t - 1e-6:
                next_t += 1.0
                for pid, f in posture.last_features.items():
                    short = dict(list(f.items())[:4])
                    print(f"t={b.t:5.2f} s  Merkmale: {str(short)[:-1]}, ...}} -> {classify(f)}")
            for e in events:
                if e.kind == "level" and not args.level:
                    continue
                print(f"t={e.t:5.2f} s  {e.label()}")
            img = cv2.cvtColor(b.video.data, cv2.COLOR_RGB2BGR)
            for sk in sks:
                draw(img, sk, src.intrinsics)
            if cli.show("Gesten", img, args) == ord("q"):
                break
    cli.close_windows(args)


if __name__ == "__main__":
    main()
