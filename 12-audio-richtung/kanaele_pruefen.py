"""Welcher Kanal ist welches Mikrofon? Laufzeiten bei jedem Klatschen messen (Kapitel 12)."""

import numpy as np

from kinectsmarthome.audio import RATE
from kinectsmarthome.audio.array import MicArray
from kinectsmarthome.audio.clap import ClapDetector
from kinectsmarthome.audio.doa import lag_samples
from kinectsmarthome.audio.source import audio_parser, open_audio

WIN = 2048


def main():
    args = audio_parser(__doc__).parse_args()
    arr = MicArray()
    exp = arr.delays(90.0) * RATE
    print("Erwartet bei Quelle rechts: " + "  ".join(
        f"K{i + 1} {e - exp[0]:+5.1f}" for i, e in enumerate(exp)))
    src = open_audio(args)
    blocks = [c.as_float() for c in src.chunks()]
    sig = np.concatenate(blocks)
    clap = ClapDetector()
    events = []
    for k, blk in enumerate(blocks):
        events += clap.process(blk.mean(axis=1), k * len(blk) / RATE)
    events += clap.flush(1e9)
    for e in sorted(events, key=lambda e: e.t):
        a = max(0, int((e.t - 0.01) * RATE))
        seg = sig[a:a + WIN]
        lags = [0.0] + [lag_samples(seg[:, 0], seg[:, c]) for c in range(1, 4)]
        order = " < ".join(f"K{i + 1}" for i in np.argsort(lags, kind="stable"))
        print(f"t={e.t:5.2f} s  gemessen:  " + "  ".join(
            f"K{i + 1} {l:+5.1f}" for i, l in enumerate(lags)) + f"   zuerst gehört: {order}")


if __name__ == "__main__":
    main()
