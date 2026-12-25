"""LED und Motor über den Hub schalten (Kapitel 16)."""

import argparse

from kinectsmarthome.config import load_config
from kinectsmarthome.hub.client import send_command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hub", help="Datenadresse des Hubs; Befehle gehen an den Port danach")
    p.add_argument("--led", choices=["off", "green", "red", "yellow", "blink_green",
                                     "blink_red_yellow"])
    p.add_argument("--neigung", type=float)
    p.add_argument("--config")
    args = p.parse_args()
    endpoint = args.hub or load_config(args.config)["hub"]["adresse"]
    cmd = {}
    if args.led:
        cmd["led"] = args.led
    if args.neigung is not None:
        cmd["tilt"] = args.neigung
    print(send_command(endpoint, cmd))


if __name__ == "__main__":
    main()
