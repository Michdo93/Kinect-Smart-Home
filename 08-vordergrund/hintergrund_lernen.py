"""Den leeren Raum lernen: Median vieler Tiefenbilder -> data/hintergrund.npy (Kapitel 8)."""

from kinectsmarthome import cli
from kinectsmarthome.config import repo_path
from kinectsmarthome.foreground import Background


def main():
    p = cli.parser(__doc__, video=False)
    p.add_argument("--bilder", type=int, default=30)
    p.add_argument("--ziel", default="data/hintergrund.npy")
    args = p.parse_args()
    frames = []
    with cli.open_source(args) as src:
        for b in src.bundles():
            frames.append(b.depth.data)
            if len(frames) >= args.bilder:
                break
    bg = Background.learn(frames)
    bg.save(repo_path(args.ziel))
    valid = bg.data[bg.data > 0]
    print(f"{len(frames)} Bilder -> {args.ziel}: gültig {100 * valid.size / bg.data.size:.1f} %, "
          f"Bereich {valid.min()}–{valid.max()} mm")


if __name__ == "__main__":
    main()
