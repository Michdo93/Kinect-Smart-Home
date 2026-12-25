"""Projektor und Kinect abstimmen: Schachbrett, Homographie, leere Fläche (Kapitel 24)."""

from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config, repo_path
from kinectsmarthome.projection import (ProjectorWindow, calibrate, chessboard_image,
                                        dark_image, learn_surface)

OUT = Path(__file__).resolve().parents[1] / "output"


def main():
    p = cli.parser(__doc__)
    p.add_argument("--bilder", type=int, default=30, help="Bilder für die leere Fläche")
    args = p.parse_args()
    cfg = load_config(args.config)
    pc = cfg.get("projektion", {}) or {}
    with cli.open_source(args) as src:
        win = ProjectorWindow(src, pc.get("fenster_x", 0))
        board, _, _ = chessboard_image()
        win.show(board)
        frames = src.bundles()
        cal = None
        for k, b in enumerate(frames):
            if k < 5:                                  # Projektor und Kamera einschwingen lassen
                continue
            cal = calibrate(b.video.data)
            if cal is not None or k > 60:
                break
        if cal is None:
            raise SystemExit("Schachbrett nicht gefunden – Raum abdunkeln, Tisch leer räumen.")
        OUT.mkdir(exist_ok=True)
        shot = cv2.cvtColor(b.video.data, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(OUT / "projektion_schachbrett.png"), shot)
        print(f"Homographie gefunden, mittlerer Fehler {cal.error_px:.2f} Projektorpixel")
        win.show(dark_image())
        depth = []
        for k, b in enumerate(frames):
            if k < 3:
                continue
            depth.append(b.depth.data)
            if len(depth) >= args.bilder:
                break
    surf, std, area = learn_surface(depth, cal)
    noise = std[area]
    print(f"Fläche: {int(area.sum())} Pixel, Entfernung {np.median(surf[area]) / 1000:.2f} m, "
          f"Rauschen Median {np.median(noise):.1f} mm, 95 % unter {np.percentile(noise, 95):.1f} mm")
    cal.save(repo_path("data/projektion.yaml"))
    np.save(repo_path("data/flaeche.npy"), surf)
    print("gespeichert: data/projektion.yaml, data/flaeche.npy")


if __name__ == "__main__":
    main()
