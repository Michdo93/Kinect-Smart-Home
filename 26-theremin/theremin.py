"""Theremin: Tonhöhe mit der rechten, Lautstärke mit der linken Hand (Kapitel 26)."""

import wave
from pathlib import Path

import cv2
import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.service import room_for_source
from kinectsmarthome.skeleton import SkeletonTracker
from kinectsmarthome.theremin import Synth, Theremin

OUT = Path(__file__).resolve().parents[1] / "output"
RATE = 48000


def save_wav(path, x, rate=RATE):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def plot(rows, path):
    w, h, m = 900, 300, 40
    img = np.full((h, w, 3), 255, np.uint8)
    t = np.array([r[0] for r in rows])
    X = lambda tt: int(m + tt / max(1e-6, t[-1]) * (w - 2 * m))
    lf = np.log2(np.array([r[1] for r in rows]))
    lo, hi = np.log2(200), np.log2(1100)
    pf = np.array([[X(a), int(h - m - (b - lo) / (hi - lo) * (h - 2 * m))] for a, b in zip(t, lf)], np.int32)
    pv = np.array([[X(a), int(h - m - r[2] * (h - 2 * m))] for a, r in zip(t, rows)], np.int32)
    for f in (220, 440, 880):
        y = int(h - m - (np.log2(f) - lo) / (hi - lo) * (h - 2 * m))
        cv2.line(img, (m, y), (w - m, y), (230, 230, 230), 1)
        cv2.putText(img, f"{f} Hz", (2, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
    cv2.polylines(img, [pv], False, (60, 160, 60), 2, cv2.LINE_AA)
    cv2.polylines(img, [pf], False, (200, 90, 30), 2, cv2.LINE_AA)
    cv2.putText(img, "Tonhoehe", (w - 140, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 90, 30), 1)
    cv2.putText(img, "Lautstaerke", (w - 140, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 160, 60), 1)
    for s in range(0, int(t[-1]) + 1, 2):
        cv2.putText(img, f"{s} s", (X(s) - 8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def main():
    p = cli.parser(__doc__)
    p.add_argument("--wav", action="store_true", help="Ton in output/theremin.wav statt abspielen")
    p.add_argument("--tonleiter", choices=["dur", "pentatonik", "chromatisch"])
    args = p.parse_args()
    cfg = load_config(args.config)
    th = Theremin(scale=args.tonleiter)
    synth = Synth(RATE)
    stream = None
    if not args.wav:
        import sounddevice as sd
        stream = sd.OutputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=256,
                                 callback=lambda out, n, t, s: out.__setitem__(
                                     (slice(None), 0), synth.render(n)))
        stream.start()
    audio, rows, still, next_t = [], [], [], 1.0
    with cli.open_source(args) as src:
        tr = SkeletonTracker(room_for_source(cfg, src), cfg, src.intrinsics)
        for b in src.bundles():
            sks = tr.update(b)
            if sks and th.pitch_point is None:
                still.append(sks[0])
                if b.t >= 2.0:                       # zwei Sekunden ruhig: Antenne setzen
                    a = th.place_antenna(sks[0])
                    print(f"Antenne bei x={a[0]:+.2f} y={a[1]:.2f} z={a[2]:.2f} m – spielen!")
                    next_t = float(round(b.t))
            if sks and th.pitch_point is not None:
                f, v = th.update(sks[0])
                synth.set_target(f, v)
                rows.append((b.t, f, v))
                if b.t >= next_t - 0.02:
                    next_t += 1.0
                    print(f"t={b.t:5.1f} s  {f:7.1f} Hz  Lautstärke {100 * v:3.0f} %")
            if args.wav:
                audio.append(synth.render(int(round(RATE / src.fps))))
    if stream is not None:
        stream.stop()
    OUT.mkdir(exist_ok=True)
    if args.wav and audio:
        x = np.concatenate(audio)
        save_wav(OUT / "theremin.wav", x)
        print(f"gespeichert: output/theremin.wav ({len(x) / RATE:.1f} s)")
    if rows:
        plot(rows, OUT / "theremin.png")
        print("gespeichert: output/theremin.png")


if __name__ == "__main__":
    main()
