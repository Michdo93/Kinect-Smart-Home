"""Entfernung in einem Messfeld – Median, Streuung, Anteil gültiger Pixel (Kapitel 5)."""

import cv2

from kinectsmarthome import cli
from kinectsmarthome.depth import colorize, measure, step_mm


def main():
    p = cli.parser(__doc__)
    p.add_argument("--punkt", nargs=2, type=int, metavar=("U", "V"),
                   help="Mitte des Messfelds (Pixel), Standard: Bildmitte")
    p.add_argument("--feld", type=int, default=21, help="Kantenlänge des Felds in Pixeln")
    p.add_argument("--alle", type=float, default=1.0, help="Ausgabe alle … Sekunden")
    args = p.parse_args()
    center = tuple(args.punkt) if args.punkt else None
    last = None
    with cli.open_source(args) as src:
        for b in src.bundles():
            m = measure(b.depth.data, center, args.feld)
            if last is None or b.t - last >= args.alle - 1e-6:
                last = b.t
                if m.ok:
                    print(f"Entfernung {m.distance_mm / 1000:.3f} m   Streuung {m.spread_mm:4.0f} mm"
                          f"   gültig {100 * m.valid_ratio:3.0f} %   "
                          f"Auflösung ≈ {step_mm(m.distance_mm):4.1f} mm")
                else:
                    print(f"kein verlässlicher Wert (gültig {100 * m.valid_ratio:.0f} %) – "
                          "zu nah, zu fern, schwarz oder spiegelnd?")
            img = colorize(b.depth.data)
            u, v = center or (320, 240)
            r = args.feld // 2
            cv2.rectangle(img, (u - r, v - r), (u + r, v + r), (255, 255, 255), 1)
            if cli.show("Messfeld", img, args) == ord("q"):
                break
    cli.close_windows(args)


if __name__ == "__main__":
    main()
