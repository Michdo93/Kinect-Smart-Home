"""Unsichtbare Schalter auswerten, Grundwerte lernen und neue Schalter anlegen (Kapitel 22)."""

import time
from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config, repo_path
from kinectsmarthome.hotspots import HotspotDetector
from kinectsmarthome.joints import J
from kinectsmarthome.service import room_for_source

GRUND = "data/hotspots_grund.yaml"
OUT = Path(__file__).resolve().parents[1] / "output"


def anlegen(args, cfg, src, room, name, hand="right"):
    from kinectsmarthome.skeleton import SkeletonTracker
    print(f"Hand ({hand}) an die Stelle des Schalters halten – 3 s ruhig …")
    tr = SkeletonTracker(room, cfg, src.intrinsics)
    j = J.HAND_RIGHT if hand == "right" else J.HAND_LEFT
    hist = []
    for b in src.bundles():
        sks = tr.update(b)
        if not sks:
            continue
        hist.append((b.t, sks[0][j].copy()))
        hist = [(t, p) for t, p in hist if b.t - t <= 3.0]
        if hist[-1][0] - hist[0][0] >= 2.9:
            P = np.array([p for _, p in hist])
            if np.max(np.linalg.norm(P - P.mean(axis=0), axis=1)) < 0.05:
                c = P.mean(axis=0)
                print("Gefunden. In config.yaml unter hotspots: eintragen:")
                print(f"  - {{name: {name}, mitte: [{c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}], groesse: 0.25}}")
                return
    print("Keine ruhige Hand gefunden.")


def main():
    p = cli.parser(__doc__)
    p.add_argument("--lernen", action="store_true", help="Grundwerte im leeren Raum lernen")
    p.add_argument("--anlegen", metavar="NAME", help="neuen Schalter mit der Hand anlegen")
    p.add_argument("--alle", type=float, default=2.0, help="Zählerstände alle … Sekunden")
    p.add_argument("--bild", type=float, nargs="*", metavar="ZEIT",
                   help="zu diesen Zeiten output/hotspots.png zeichnen")
    args = p.parse_args()
    cfg = load_config(args.config)
    with cli.open_source(args) as src:
        room = room_for_source(cfg, src)
        if args.anlegen:
            return anlegen(args, cfg, src, room, args.anlegen, cfg["gesten"].get("hand", "right"))
        det = HotspotDetector.from_config(cfg, room, src.intrinsics)
        if not det.hotspots:
            raise SystemExit("Keine Hotspots in der Konfiguration (Abschnitt hotspots).")
        frames, learning = [], args.lernen or args.sim or not det.load_baseline(repo_path(GRUND))
        if not learning:
            print(f"Grundwerte aus {GRUND}")
        next_t, shots = None, []
        for b in src.bundles():
            d = b.depth.data
            if learning:
                frames.append(d)
                if len(frames) < 15:
                    continue
                print(f"Grundwerte: {det.learn(frames)}")
                learning = False
                if args.lernen:
                    det.save_baseline(repo_path(GRUND))
                    print(f"gespeichert: {GRUND}")
                    return
                continue
            t0 = time.perf_counter()
            events = det.process(d, b.t)
            ms = 1000 * (time.perf_counter() - t0)
            next_t = b.t if next_t is None else next_t
            for e in events:
                extra = f"  ({e.value} Punkte)" if e.value is not None else ""
                print(f"t={e.t:5.2f} s  {e}{extra}")
            if b.t >= next_t - 1e-6:
                next_t += args.alle
                cols = "  ".join(f"{h.name} {int(n):4d}{'*' if h.active else ' '}"
                                 for h, n in zip(det.hotspots, det.last_counts))
                print(f"t={b.t:5.2f} s  {cols}  ({ms:.1f} ms)")
            if args.bild and any(abs(b.t - z) < 0.5 / src.fps for z in args.bild):
                shots.append(draw(b, det, src.intrinsics))
                if len(shots) == len(args.bild):
                    OUT.mkdir(exist_ok=True)
                    cv2.imwrite(str(OUT / "hotspots.png"), np.hstack(shots))
                    print("gespeichert: output/hotspots.png")
            if cli.show("Hotspots", draw(b, det, src.intrinsics), args) == ord("q"):
                break


def draw(b, det, intr):
    img = cv2.cvtColor(b.video.data, cv2.COLOR_RGB2BGR) if b.video is not None else \
        cv2.cvtColor((b.depth.data / 20).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for h in det.hotspots:
        c, s = h.center, h.size / 2
        corners = np.array([[c[0] + dx * s[0], c[1] + dy * s[1], c[2] + dz * s[2]]
                            for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)])
        pc = det.room.to_camera(corners)
        uv = np.stack([intr.fx * pc[:, 0] / pc[:, 2] + intr.cx,
                       intr.fy * pc[:, 1] / pc[:, 2] + intr.cy], 1).astype(int)
        col = (0, 220, 0) if h.active else (0, 200, 255)
        for i in range(8):
            for k in range(i + 1, 8):
                if bin(i ^ k).count("1") == 1:
                    cv2.line(img, tuple(uv[i]), tuple(uv[k]), col, 2, cv2.LINE_AA)
        cv2.putText(img, h.name, tuple(uv[0] + [0, 14]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return img


if __name__ == "__main__":
    main()
