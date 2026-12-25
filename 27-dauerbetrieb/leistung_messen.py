"""Was kostet welches Modul? Rechenzeit je Bild messen (Kapitel 27)."""

import time

import numpy as np

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.foreground import Background, clean_mask, find_blobs
from kinectsmarthome.hub.protocol import encode_array
from kinectsmarthome.pipeline import Pipeline
from kinectsmarthome.service import room_for_source


def stats(vals):
    a = 1000 * np.array(vals)
    return float(a.mean()), float(np.percentile(a, 95))


def main():
    p = cli.parser(__doc__)
    p.add_argument("--bilder", type=int, default=100)
    args = p.parse_args()
    cfg = load_config(args.config)
    cfg["_sim"] = bool(args.sim)
    with cli.open_source(args) as src:
        room = room_for_source(cfg, src)
        pipe = Pipeline(cfg, room, src.intrinsics)
        bg, learn, n = None, [], 0
        fg_t, total_t, enc_d, enc_v = [], [], [], []
        t_start = time.perf_counter()
        for b in src.bundles():
            t0 = time.perf_counter()
            pipe.process(b)
            t1 = time.perf_counter()
            if bg is None:
                learn.append(b.depth.data)
                if len(learn) >= 15:
                    bg = Background.learn(learn)
            else:
                find_blobs(clean_mask(bg.mask(b.depth.data)), b.depth.data, room, src.intrinsics)
            t2 = time.perf_counter()
            if bg is not None and len(learn) > 15:
                fg_t.append(t2 - t1)
            learn.append(None) if bg is not None else None
            total_t.append(t2 - t0)
            a = time.perf_counter()
            encode_array("depth", b.depth.data, 0, 0.0, "zlib")
            c = time.perf_counter()
            if b.video is not None:
                encode_array("video", b.video.data, 0, 0.0, "jpeg")
            enc_d.append(c - a)
            enc_v.append(time.perf_counter() - c)
            n += 1
            if n >= args.bilder:
                break
        wall = time.perf_counter() - t_start
    names = {"hotspots": "Hotspots (Tiefe)", "skelett": "Skelett" + (" (Sim.: ohne Netz)" if args.sim else ""),
             "gesten": "Gesten"}
    print(f"{n} Bilder, {n / wall:.1f} Bilder/s gesamt (Quelle: {src.name})\n")
    print(f"{'Modul':<32} {'Mittel':>8} {'95 %':>8}")
    if pipe.timings.get("hotspots"):
        print(f"{names['hotspots']:<32} {stats(pipe.timings['hotspots'])[0]:6.1f} ms {stats(pipe.timings['hotspots'])[1]:6.1f} ms")
    print(f"{'Vordergrund + Objekte':<32} {stats(fg_t)[0]:6.1f} ms {stats(fg_t)[1]:6.1f} ms")
    for k in ("skelett", "gesten"):
        if pipe.timings.get(k):
            m, q = stats(pipe.timings[k])
            print(f"{names[k]:<32} {m:6.1f} ms {q:6.1f} ms")
    m, q = stats(total_t)
    print(f"{'Summe je Bild':<32} {m:6.1f} ms {q:6.1f} ms")
    for label, vals in (("Kodieren depth=zlib", enc_d), ("Kodieren video=jpeg", enc_v)):
        m, q = stats(vals)
        print(f"{label:<32} {m:6.1f} ms {q:6.1f} ms")
    from kinectsmarthome.audio.doa import DoaEstimator
    doa, blk, ts = DoaEstimator(), np.random.default_rng(0).normal(0, 0.01, (2048, 4)), []
    for _ in range(30):
        a = time.perf_counter()
        doa.estimate(blk)
        ts.append(time.perf_counter() - a)
    m, q = stats(ts)
    print(f"{'Richtung (2048 Samples)':<32} {m:6.1f} ms {q:6.1f} ms")


if __name__ == "__main__":
    main()
