"""100 Bilder, dieselben drei Pixel: Wie stark rauscht die Kinect? (Kapitel 5)"""

import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.depth import step_mm

PIXELS = [(320, 240), (320, 100), (120, 300)]      # Kiste, Wand, Stuhl im Messplatz


def main():
    p = cli.parser(__doc__)
    p.add_argument("--bilder", type=int, default=100)
    p.add_argument("--pixel", nargs="+", type=int, metavar="U V",
                   help="eigene Pixel als Paare: u1 v1 u2 v2 …")
    args = p.parse_args()
    pixels = PIXELS
    if args.pixel:
        pixels = list(zip(args.pixel[0::2], args.pixel[1::2]))
    values = {px: [] for px in pixels}
    kw = {"loop": True} if args.sim else {}          # Simulator: Szene wiederholen
    with cli.open_source(args, **kw) as src:
        for n, b in enumerate(src.bundles(), 1):
            for (u, v) in pixels:
                values[(u, v)].append(int(b.depth.data[v, u]))
            if n >= args.bilder:
                break
    print("      Pixel   Median     min     max    Std  Stufen  Theorie")
    for (u, v), vals in values.items():
        a = np.array([x for x in vals if x > 0])
        if a.size == 0:
            print(f"({u},{v})   kein gültiger Wert in {len(vals)} Bildern")
            continue
        med = np.median(a)
        print(f"({u},{v}){'':<4}{med:5.0f}   {a.min():5d}   {a.max():5d}  {a.std():5.1f}"
              f"   {len(np.unique(a)):5d}  {step_mm(med):5.1f} mm")


if __name__ == "__main__":
    main()
