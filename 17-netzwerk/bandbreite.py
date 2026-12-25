"""Wie groß wird ein Bild in jeder Kodierung – und was heißt das für das Netz? (Kapitel 17)"""

import time

import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.hub.protocol import decode_array, encode_array

CODECS = {"depth": ("raw", "zlib", "png"), "video": ("raw", "zlib", "png", "jpeg")}


def measure(topic, arr, codec, reps=5):
    enc = dec = 0.0
    for _ in range(reps):
        t0 = time.perf_counter()
        parts = encode_array(topic, arr, 1, 0.0, codec)
        t1 = time.perf_counter()
        _, _, back = decode_array(parts)
        t2 = time.perf_counter()
        enc += t1 - t0
        dec += t2 - t1
    size = len(parts[2])
    diff = np.abs(back.astype(np.int32) - arr.astype(np.int32))
    return size, 1000 * enc / reps, 1000 * dec / reps, float(diff.mean())


def main():
    p = cli.parser(__doc__)
    p.add_argument("--zeit", type=float, default=5.0, help="Bild nach … Sekunden nehmen")
    args = p.parse_args()
    with cli.open_source(args) as src:
        for b in src.bundles():
            if not args.sim or b.t >= args.zeit - 1e-6:
                break
    frames = {"depth": b.depth.data, "video": b.video.data}
    print("Thema  Kodierung   je Bild   bei 30/s  kodieren dekodieren  verlustfrei")
    for topic, codecs in CODECS.items():
        for codec in codecs:
            size, enc, dec, err = measure(topic, frames[topic], codec)
            lossless = "ja" if err == 0 else f"nein (Ø {err:.1f})"
            print(f"{topic:<6} {codec:<6} {size / 1024:9.0f} kB {size * 8 * 30 / 1e6:7.1f} Mbit "
                  f"{enc:7.1f} ms {dec:8.1f} ms  {lossless}")
    if args.sim:
        print("\nHinweis: Die Farbbilder des Simulators sind glatt und rauschfrei – zlib/png wirken\n"
              "hier viel zu gut. Echte Kamerabilder rauschen; dort bleibt nur JPEG klein.")
    print("\nAudio  raw        16 kB je 1024 Samples   ≈ 2,0 Mbit/s (4 × 32 Bit × 16 kHz)")


if __name__ == "__main__":
    main()
