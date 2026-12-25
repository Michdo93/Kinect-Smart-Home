"""Motor und Beschleunigungssensor: Neigung lesen und setzen (Kapitel 7)."""

import time

from kinectsmarthome import cli
from kinectsmarthome.geometry import tilt_from_accel


def report(m):
    a = m.accel
    tilt, roll = tilt_from_accel(a)
    print(f"Motor {m.tilt_deg:+5.1f}°   Beschleunigung ({a[0]:+.2f}, {a[1]:+.2f}, {a[2]:+.2f}) m/s²"
          f"   -> Neigung {tilt:+5.1f}°, Schräglage {roll:+5.1f}°")


def main():
    p = cli.parser(__doc__, video=False)
    p.add_argument("--setze", type=float, metavar="GRAD", help="Motor auf diesen Winkel fahren")
    p.add_argument("--laufend", action="store_true", help="fortlaufend ausgeben")
    args = p.parse_args()
    with cli.open_source(args) as src:
        frames = src.bundles()
        next(frames)
        if args.setze is not None:
            print(f"Motor fährt auf {args.setze:.0f}° …")
            src.set_tilt(args.setze)
            # warten, bis der Motor steht: Winkel ändert sich eine halbe Sekunde nicht mehr
            last, still_since = None, None
            for b in frames:
                m = src.motion()
                if m is None:
                    continue
                if last is not None and abs(m.tilt_deg - last) < 0.25:
                    still_since = still_since or b.t
                    if b.t - still_since >= 0.5:
                        break
                else:
                    still_since = None
                last = m.tilt_deg
        for b in frames:
            m = src.motion()
            if m is not None:
                report(m)
                if not args.laufend:
                    break
                time.sleep(0.5) if not src.realtime else None


if __name__ == "__main__":
    main()
