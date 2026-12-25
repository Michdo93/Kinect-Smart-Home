"""Eigene Geste vormachen und als Vorlage speichern (data/gesten/NAME_NN.npy, Kapitel 10)."""

import importlib.util
from pathlib import Path

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.dtw import TEMPLATE_DIR, MovementSegmenter, load_templates, save_template
from kinectsmarthome.skeleton import SkeletonTracker

_spec = importlib.util.spec_from_file_location(
    "skelett", Path(__file__).resolve().parents[1] / "09-skelett" / "skelett.py")
skelett = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(skelett)


def main():
    p = cli.parser(__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--anzahl", type=int, default=3)
    p.add_argument("--hand", choices=("right", "left"), default="right")
    p.add_argument("--ab", type=float, default=0.0, help="Simulator: erst ab dieser Zeit")
    args = p.parse_args()
    cfg = load_config(args.config)
    print(f"Bereit: Hand heben, Geste „{args.name}“ ausführen, Hand sinken lassen.")
    seg, n = MovementSegmenter(args.hand), 0
    kw = {"start": args.ab} if args.sim else {}
    with cli.open_source(args, **kw) as src:
        tracker = SkeletonTracker(skelett.room_for(args, cfg, src), cfg, src.intrinsics)
        for b in src.bundles():
            sks = tracker.update(b)
            if not sks:
                continue
            r = seg.update(sks[0], b.t)
            if r is None:
                continue
            t0, t1, feats = r
            n += 1
            path = save_template(args.name, feats)
            print(f"  Aufnahme {n}: {len(feats)} Bilder ({t1 - t0:.1f} s) -> {path.name}")
            if n >= args.anzahl:
                break
    total = len(load_templates(TEMPLATE_DIR).get(args.name, []))
    print(f"{n} Vorlage(n) für „{args.name}“, insgesamt {total}.")


if __name__ == "__main__":
    main()
