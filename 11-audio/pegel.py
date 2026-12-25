"""Spitzenpegel aller vier Kanäle als Balken (Kapitel 11)."""

from kinectsmarthome.audio.features import bar, channel_levels
from kinectsmarthome.audio.source import audio_parser, open_audio


def main():
    p = audio_parser(__doc__)
    p.add_argument("--alle", type=float, default=0.5, help="Ausgabe alle … Sekunden")
    args = p.parse_args()
    peak, t_start = None, None
    for ch in open_audio(args).chunks():
        lv = channel_levels(ch.as_float())
        if t_start is None:
            t_start = ch.t
        peak = lv if peak is None else [max(a, b) for a, b in zip(peak, lv)]
        if ch.t + ch.duration - t_start >= args.alle - 1e-6:
            print(f"t={t_start:5.1f} s  " + "  ".join(
                f"K{i + 1} {db:6.1f} {bar(db)}" for i, db in enumerate(peak)))
            peak, t_start = None, None


if __name__ == "__main__":
    main()
