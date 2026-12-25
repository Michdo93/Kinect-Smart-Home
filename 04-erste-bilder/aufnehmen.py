"""Tiefe, Farbe, Zeit und Bewegungssensor aufnehmen; abspielen mit --replay (Kapitel 4)."""

from pathlib import Path

from kinectsmarthome import cli
from kinectsmarthome.sources.replay import save_recording


def main():
    p = cli.parser(__doc__)
    p.add_argument("ziel", help="Datei, z. B. data/aufnahme.npz")
    p.add_argument("--sekunden", type=float, default=5.0)
    p.add_argument("--fps", type=float, default=10.0, help="Bilder je Sekunde in der Datei")
    args = p.parse_args()
    if not args.sim and not args.replay and not args.hub:
        print(f"Aufnahme läuft {args.sekunden:.0f} s …")
    frames, t0, next_t = [], None, 0.0
    with cli.open_source(args) as src:
        for b in src.bundles():
            t0 = b.t if t0 is None else t0
            rel = b.t - t0
            if rel > args.sekunden + 1e-3:
                break
            if rel + 1e-3 >= next_t:
                frames.append(b)
                next_t += 1.0 / args.fps
    n = save_recording(args.ziel, frames)
    size = Path(args.ziel).stat().st_size / 1e6
    print(f"{args.ziel}: {n} Bilder, {size:.1f} MB")


if __name__ == "__main__":
    main()
