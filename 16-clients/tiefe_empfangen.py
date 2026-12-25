"""Tiefenbilder vom Hub empfangen und zählen – auch absichtlich langsam (Kapitel 16)."""

import argparse
import time

from kinectsmarthome.config import load_config
from kinectsmarthome.hub.client import HubClient


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hub", help="Adresse des Hubs (Standard aus config.yaml)")
    p.add_argument("--sekunden", type=float, default=5.0)
    p.add_argument("--langsam", type=float, default=0.0, help="so viele Sekunden je Bild rechnen")
    p.add_argument("--alle", action="store_true", help="jedes Bild nehmen, nicht das neueste")
    p.add_argument("--config")
    args = p.parse_args()
    endpoint = args.hub or load_config(args.config)["hub"]["adresse"]
    c = HubClient(endpoint, ("depth",), timeout_ms=3000)
    t0 = t_rep = time.monotonic()
    n = 0
    for topic, head, depth in c.messages(newest=not args.alle):
        n += 1
        if args.langsam:
            time.sleep(args.langsam)                 # „Auswertung“
        now = time.monotonic()
        if now - t_rep >= 1.0:
            print(f"{n / (now - t_rep):5.1f} Bilder/s  Nr. {head['seq']:6d}  verpasst {c.missed:4d}  "
                  f"übersprungen {c.skipped:4d}  Mitte {depth[240, 320]:5d} mm  ({head['codec']})")
            n, t_rep = 0, now
        if now - t0 >= args.sekunden:
            break
    else:
        print("Keine Bilder – läuft der Hub? python3 15-hub/kinect_hub.py")
    c.close()


if __name__ == "__main__":
    main()
