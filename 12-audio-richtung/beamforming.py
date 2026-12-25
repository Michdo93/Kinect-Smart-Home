"""Delay-and-Sum: Sprache vom Sofa gegen den Fernseher hervorheben (Kapitel 12)."""

from pathlib import Path

import numpy as np

from kinectsmarthome.audio import RATE
from kinectsmarthome.audio.beamform import delay_and_sum
from kinectsmarthome.audio.doa import DoaEstimator
from kinectsmarthome.audio.features import level_dbfs
from kinectsmarthome.audio.source import audio_parser, open_audio, write_wav

OUT = Path(__file__).resolve().parents[1] / "output"


def main():
    p = audio_parser(__doc__)
    p.add_argument("--von", type=float, required=True)
    p.add_argument("--bis", type=float, required=True)
    p.add_argument("--sprache-ab", type=float, required=True,
                   help="ab hier spricht jemand (davor nur Störung)")
    args = p.parse_args()
    sig = np.concatenate([c.as_float() for c in open_audio(args).chunks()])
    seg = sig[int(args.von * RATE):int(args.bis * RATE)].astype(np.float64)
    k = int((args.sprache_ab - args.von) * RATE)
    ang, q = DoaEstimator().estimate(seg[k:])
    print(f"Richtung des Nutzsignals: {ang:+.0f}° (Güte {q:.2f})")
    mono = seg.mean(axis=1)
    beam = delay_and_sum(seg, ang)
    OUT.mkdir(exist_ok=True)
    write_wav(OUT / "mono.wav", mono)
    write_wav(OUT / "beam.wav", beam)
    print("gespeichert: mono.wav, beam.wav")
    for name, x in (("mono", mono), ("beam", beam)):
        n, s = level_dbfs(x[:k]), level_dbfs(x[k:])
        print(f"{name}  Störung {n:6.1f} dBFS   Sprache+Störung {s:6.1f} dBFS   Abstand {s - n:5.1f} dB")


if __name__ == "__main__":
    main()
