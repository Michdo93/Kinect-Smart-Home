"""Punktwolke eines Bildes mit Farben als PLY-Datei (Kapitel 6)."""

from pathlib import Path


from kinectsmarthome import cli


def write_ply(path, pts, colors):
    """ASCII-PLY: öffnet MeshLab, CloudCompare und Blender."""
    with open(path, "w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(pts, colors):
            f.write(f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}\n")


def main():
    p = cli.parser(__doc__)
    p.add_argument("--zeit", type=float, default=4.0, help="Bild nach … Sekunden nehmen")
    p.add_argument("--schritt", type=int, default=2, help="nur jedes n-te Pixel")
    p.add_argument("--ziel", default="punktwolke.ply")
    args = p.parse_args()
    with cli.open_source(args) as src:
        for b in src.bundles():
            if b.t >= args.zeit - 1e-6 or not args.sim:
                break
        intr = src.intrinsics
        depth, rgb = b.depth.data, b.video.data
    s = args.schritt
    pts = intr.point_cloud(depth, step=s)
    m = depth[::s, ::s] > 0
    colors = rgb[::s, ::s][m]
    write_ply(args.ziel, pts, colors)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    print(f"{len(pts)} Punkte -> {Path(args.ziel).name}")
    print(f"x {lo[0]:+.2f} … {hi[0]:+.2f} m   y {lo[1]:+.2f} … {hi[1]:+.2f} m   "
          f"z {lo[2]:.2f} … {hi[2]:.2f} m")
    fh, fv = intr.fov_deg()
    print(f"Öffnungswinkel: {fh:.1f}° × {fv:.1f}°")


if __name__ == "__main__":
    main()
