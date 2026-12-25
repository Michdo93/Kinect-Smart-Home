"""Raumlage der Kinect aus dem Fußboden messen und in data/raum.yaml speichern (Kapitel 7)."""

import warnings

import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import repo_path
from kinectsmarthome.geometry import fit_floor, save_room, tilt_from_accel


def main():
    p = cli.parser(__doc__, video=False)
    p.add_argument("--bilder", type=int, default=10, help="Median über so viele Bilder")
    p.add_argument("--ziel", default="data/raum.yaml")
    args = p.parse_args()
    stack, motion = [], None
    with cli.open_source(args) as src:
        intr = src.intrinsics
        for b in src.bundles():
            stack.append(b.depth.data.astype(np.float32))
            motion = src.motion() or b.motion
            if len(stack) >= args.bilder:
                break
    s = np.stack(stack)
    s[s == 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # Pixel, die nie gültig waren
        depth = np.nan_to_num(np.nanmedian(s, axis=0), nan=0).astype(np.uint16)
    pts = intr.point_cloud(depth, step=3)
    hint = tilt_from_accel(motion.accel)[0] if motion is not None else 0.0
    room, floor = fit_floor(pts, tilt_hint_deg=hint)
    if room is None:
        raise SystemExit("Kein Fußboden gefunden – sieht die Kinect freien Boden im unteren Bildteil?")
    print(f"Fußboden: {len(floor)} von {len(pts)} Punkten ({100 * len(floor) / len(pts):.0f} %)")
    print(f"Höhe der Kinect über dem Boden: {room.height_m:.3f} m")
    motor = f"{motion.tilt_deg:+.1f}°" if motion is not None else "–"
    print(f"Neigung: {room.tilt_deg:+.1f}° (Motor meldet {motor})   "
          f"Schräglage: {room.roll_deg:+.1f}°")
    y = room.to_room(floor)[:, 1] * 1000
    print(f"Kontrolle: Bodenpunkte im Raum bei Y = {y.mean():+.1f} mm (± {y.std():.1f} mm)")
    save_room(room, repo_path(args.ziel), "Fußboden (RANSAC)")
    print(f"gespeichert: {args.ziel}")


if __name__ == "__main__":
    main()
