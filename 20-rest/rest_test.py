"""Erste Verbindung zur REST-API: Zustand lesen, Befehl senden, erneut lesen (Kapitel 20)."""

import argparse
import os
import time

from openhab import Items, OpenHABClient

from kinectsmarthome.config import load_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--item", default="iMultimedia_Hue_Lampen_Schalter")
    p.add_argument("--url", help="überschreibt openhab.url aus config.yaml")
    p.add_argument("--config")
    args = p.parse_args()
    oh = load_config(args.config or os.environ.get("KINECT_CONFIG"))["openhab"]
    url = args.url or oh.get("url", "http://127.0.0.1:8080")
    client = OpenHABClient(url=url, token=oh.get("token") or None)
    items = Items(client)

    t0 = time.perf_counter()
    vorher = items.getItemState(args.item)
    t1 = time.perf_counter()
    neu = "OFF" if str(vorher).strip() == "ON" else "ON"
    res = items.sendCommand(args.item, neu)
    t2 = time.perf_counter()
    nachher = items.getItemState(args.item)
    t3 = time.perf_counter()
    if isinstance(res, dict) and "error" in res:
        raise SystemExit(f"Befehl abgelehnt: {res['error']}")

    print(f"openHAB:  {url}")
    print(f"vorher:   {args.item} = {vorher}   ({(t1 - t0) * 1000:.0f} ms)")
    print(f"Befehl:   {neu}                       ({(t2 - t1) * 1000:.0f} ms)")
    print(f"nachher:  {args.item} = {nachher}   ({(t3 - t2) * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
