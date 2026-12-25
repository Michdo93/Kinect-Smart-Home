"""Das Infrarotbild mit dem Punktmuster (Kapitel 4). Farbe und IR gibt es nur abwechselnd."""

from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli

OUT = Path(__file__).resolve().parents[1] / "output"


def main():
    args = cli.parser(__doc__).parse_args()
    ir = None
    with cli.open_source(args, video="ir") as src:
        for n, b in enumerate(src.bundles(), 1):
            ir = b.video.data
            if n % 30 == 1:
                dots = np.count_nonzero(ir > 60)
                print(f"Bild {b.depth.seq:5d}: helle Punkte {dots:6d}, "
                      f"Mittelwert {ir.mean():5.1f}")
            key = cli.show("Kinect: Infrarot", ir, args)
            if key == ord("q"):
                break
    cli.close_windows(args)
    if ir is not None:
        OUT.mkdir(exist_ok=True)
        cv2.imwrite(str(OUT / "ir.png"), ir)
        print("gespeichert: output/ir.png")


if __name__ == "__main__":
    main()
