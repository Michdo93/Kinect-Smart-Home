"""Alle vier Kanäle als WAV mit 32 Bit aufnehmen (Kapitel 11)."""

from pathlib import Path

import numpy as np

from kinectsmarthome.audio import CHANNELS, RATE
from kinectsmarthome.audio.source import open_audio, audio_parser, write_wav


def main():
    p = audio_parser(__doc__)
    p.add_argument("--dauer", type=float, default=10.0)
    p.add_argument("--ziel", default="output/aufnahme.wav")
    args = p.parse_args()
    blocks, n = [], 0
    for ch in open_audio(args).chunks():
        blocks.append(ch.as_float())
        n += len(ch.data)
        if n >= args.dauer * RATE:
            break
    data = np.concatenate(blocks)[: int(args.dauer * RATE)]
    write_wav(Path(__file__).resolve().parents[1] / args.ziel, data)
    print(f"{len(data) / RATE:.1f} s, {CHANNELS} Kanäle, {RATE} Hz -> {args.ziel}")


if __name__ == "__main__":
    main()
