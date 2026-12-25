"""Richtung von Klatschen, Klopfen und – mit --laufend – dem Lautesten im Raum (Kapitel 12)."""

from pathlib import Path

import numpy as np

from kinectsmarthome.audio import RATE
from kinectsmarthome.audio.clap import ClapDetector
from kinectsmarthome.audio.doa import DoaEstimator
from kinectsmarthome.audio.features import level_dbfs
from kinectsmarthome.audio.source import audio_parser, open_audio

WIN = 2048
OUT = Path(__file__).resolve().parents[1] / "output"


def true_angle(src, t):
    """Simulator: wahrer Winkel des Geräuschs, das zu dieser Zeit beginnt."""
    scene = getattr(src, "scene", None)
    if scene is None:
        return None
    cands = [s for s in scene.sounds if s.kind != "fernseher" and abs(s.t - t) < 0.1]
    return cands[0].azimuth_deg if cands else None


def main():
    p = audio_parser(__doc__)
    p.add_argument("--paare", action="store_true", help="auch die Winkel je Mikrofonpaar")
    p.add_argument("--laufend", action="store_true", help="alle 0,5 s das Lauteste verfolgen")
    p.add_argument("--schwelle", type=float, default=-40.0, help="dBFS für --laufend")
    p.add_argument("--bild", action="store_true", help="output/srp_phat.png zeichnen")
    args = p.parse_args()
    src = open_audio(args)
    blocks = [c.as_float() for c in src.chunks()]
    sig = np.concatenate(blocks)
    doa = DoaEstimator()
    clap = ClapDetector()
    events = []
    for k, blk in enumerate(blocks):
        events += clap.process(blk.mean(axis=1), k * len(blk) / RATE)
    events += clap.flush(1e9)
    curves = []
    for e in sorted(events, key=lambda e: e.t):
        a = max(0, int((e.t - 0.005) * RATE))
        seg = sig[a:a + WIN]
        ang, q = doa.estimate(seg)
        truth = true_angle(src, e.t)
        wahr = f"  (wahr {truth:+5.1f}°)" if truth is not None else ""
        print(f"t={e.t:5.2f} s  {e.name:<9} {e.kind}  Richtung {ang:+5.0f}°  Güte {q:.2f}{wahr}")
        if args.paare:
            pa = doa.pair_angles(seg)
            print("           Paare: " + "  ".join(
                f"{i + 1}-{j + 1}: {v:+4.0f}°" for (i, j), v in pa.items()))
        curves.append((e, doa.scores(seg)[0], truth))
    if args.laufend:
        hop = RATE // 2
        for a in range(0, len(sig) - 4 * WIN, hop):
            seg = sig[a:a + 4 * WIN]
            db = level_dbfs(seg.mean(axis=1))
            if db < args.schwelle:
                continue
            ang, q = doa.estimate(seg)
            print(f"t={(a + 4 * WIN) / RATE:5.2f} s  laufend  {db:5.1f} dBFS  Richtung {ang:+5.0f}°"
                  f"  Güte {q:.2f}")
    if args.bild and curves:
        draw(doa.angles, curves)


def draw(angles, curves):
    import cv2
    w, h = 900, 300
    img = np.full((h, w, 3), 255, np.uint8)
    colors = [(200, 90, 30), (40, 160, 40), (30, 60, 200)]
    for k in range(-90, 91, 30):
        x = int(40 + (k + 90) / 180 * (w - 60))
        cv2.line(img, (x, 20), (x, h - 30), (230, 230, 230), 1)
        cv2.putText(img, f"{k:+d}", (x - 14, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    for (e, s, truth), col in zip(curves, colors):
        s = (s - s.min()) / (s.max() - s.min() + 1e-12)
        pts = np.array([[40 + (a + 90) / 180 * (w - 60), h - 30 - v * (h - 60)]
                        for a, v in zip(angles, s)], np.int32)
        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
        cv2.putText(img, f"{e.name} {e.t:.1f} s", (int(pts[np.argmax(s)][0]) + 5, 34 + 16 * colors.index(col)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    OUT.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT / "srp_phat.png"), img)
    print("gespeichert: output/srp_phat.png")


if __name__ == "__main__":
    main()
