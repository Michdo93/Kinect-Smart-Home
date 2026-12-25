"""Klatschen (einfach/doppelt) und Klopfen erkennen, optional laute Ereignisse (Kapitel 11)."""

from kinectsmarthome.audio.clap import ClapDetector, LoudDetector
from kinectsmarthome.audio.source import audio_parser, open_audio


def main():
    p = audio_parser(__doc__)
    p.add_argument("--laut", type=float, metavar="DBFS", help="auch laut:start/end melden")
    args = p.parse_args()
    clap = ClapDetector()
    loud = LoudDetector(args.laut) if args.laut is not None else None
    t_end = 0.0
    for ch in open_audio(args).chunks():
        x = ch.as_float()
        mono = x.mean(axis=1)
        events = clap.process(mono, ch.t)
        if loud:
            events += loud.process(mono, ch.t)
        for e in events:
            print(f"t={e.t:5.2f} s  {e}   (Grundrauschen {clap.noise_db:.0f} dBFS)")
        t_end = ch.t + ch.duration
    for e in clap.flush(t_end + 1.0):
        print(f"t={e.t:5.2f} s  {e}   (Grundrauschen {clap.noise_db:.0f} dBFS)")


if __name__ == "__main__":
    main()
