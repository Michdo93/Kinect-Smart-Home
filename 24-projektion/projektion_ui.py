"""Die projizierte Oberfläche: Berührungen erkennen und an openHAB schicken (Kapitel 24)."""

import os
import time
from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config, repo_path
from kinectsmarthome.projection import (Calibration, ProjectorWindow, TouchSurface, TouchUI)

OUT = Path(__file__).resolve().parents[1] / "output"
HERE = Path(__file__).resolve().parent


def make_sender(args, cfg):
    if args.trocken:
        return None
    from openhab import Items, OpenHABClient
    oh = cfg["openhab"]
    return Items(OpenHABClient(url=args.url or oh["url"], token=oh.get("token") or None))


def main():
    p = cli.parser(__doc__)
    p.add_argument("--trocken", action="store_true", help="nichts an openHAB senden")
    p.add_argument("--url")
    p.add_argument("--oberflaeche", default=str(HERE / "oberflaeche.yaml"))
    p.add_argument("--bild", type=float, metavar="ZEIT",
                   help="output/projektion_bild.png und projektion_kamera.png speichern")
    args = p.parse_args()
    cfg = load_config(args.config or os.environ.get("KINECT_CONFIG"))
    pc = cfg.get("projektion", {}) or {}
    try:
        cal = Calibration.load(repo_path("data/projektion.yaml"))
        surface = np.load(repo_path("data/flaeche.npy"))
    except FileNotFoundError:
        raise SystemExit("Erst kalibrieren: python3 24-projektion/projektion_kalibrieren.py")
    ui = TouchUI.load(args.oberflaeche)
    touch = TouchSurface(surface, cal, touch_max=float(pc.get("touch_max", 40.0)))
    items = make_sender(args, cfg)
    if items is not None:
        for el in ui.elements:                      # Ausgangszustand aus openHAB
            st = items.getItemState(el.item)
            if isinstance(st, str):
                el.state = st.strip() == "ON"
                if el.kind == "slider" and st.strip().replace(".", "", 1).isdigit():
                    el.value = int(float(st))
    n, times = 0, []
    with cli.open_source(args) as src:
        win = ProjectorWindow(src, pc.get("fenster_x", 0))
        touches = []
        for b in src.bundles():
            win.show(ui.render(touches))
            n += 1
            t0 = time.perf_counter()
            touches = touch.detect(b.depth.data)
            events = ui.update(touches, b.t)
            times.append(time.perf_counter() - t0)
            for e in events:
                x, y = e.extra["proj"]
                print(f"t={e.t:5.2f} s  {e.label()} bei ({x}, {y}) px, {e.extra['hoehe_mm']} mm")
                if items is not None:
                    res = items.sendCommand(e.extra["item"], str(e.value))
                    if isinstance(res, dict) and "error" in res:
                        print(f"           openHAB: {res['error']}")
            if args.bild is not None and abs(b.t - args.bild) < 0.5 / src.fps:
                OUT.mkdir(exist_ok=True)
                cv2.imwrite(str(OUT / "projektion_bild.png"),
                            cv2.cvtColor(ui.render(touches), cv2.COLOR_RGB2BGR))
                cam = cv2.cvtColor(b.video.data, cv2.COLOR_RGB2BGR)
                for tc in touches:
                    cv2.circle(cam, tc.cam, 8, (0, 0, 255), 2, cv2.LINE_AA)
                board = OUT / "projektion_schachbrett.png"
                left = cv2.imread(str(board)) if board.exists() else np.zeros_like(cam)
                cv2.imwrite(str(OUT / "projektion_kamera.png"), np.hstack([left, cam]))
    print(f"{n} Bilder, Erkennung im Mittel {1000 * np.mean(times):.1f} ms")


if __name__ == "__main__":
    main()
