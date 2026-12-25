"""Tiefenbilder aus dem gemeinsamen Speicher lesen – ohne Netzwerk (Kapitel 16)."""

import argparse
import time

from kinectsmarthome.hub.shm import DepthShm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="kinect_depth")
    p.add_argument("--sekunden", type=float, default=3.0)
    args = p.parse_args()
    try:
        shm = DepthShm(args.name)
    except FileNotFoundError:
        raise SystemExit(f"Kein Speicherbereich {args.name} – läuft der Hub?")
    h, w = shm.shape
    t0 = t_rep = time.monotonic()
    last, n, read_ms = None, 0, []
    while time.monotonic() - t0 < args.sekunden:
        r = shm.wait_new(last, timeout=2.0)
        if r is None:
            raise SystemExit("Keine neuen Bilder – läuft der Hub noch?")
        t1 = time.perf_counter()
        shm.read()                                   # nur zum Messen: eine Kopie
        read_ms.append((time.perf_counter() - t1) * 1000)
        last = r[0]
        n += 1
        now = time.monotonic()
        if now - t_rep >= 1.0:
            print(f"Bild {last:6d}  {w}×{h}   {n / (now - t_rep):4.1f}/s  lesen "
                  f"{sum(read_ms) / len(read_ms):.2f} ms  wiederholt {shm.retries}")
            n, t_rep, read_ms = 0, now, []
    shm.close()


if __name__ == "__main__":
    main()
