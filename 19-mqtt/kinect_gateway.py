"""Ansatz A: Kinect-Ereignisse an MQTT; openHAB entscheidet mit Regeln (Kapitel 19)."""

import logging
import os
import signal

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.mqtt import EventEncoder, KinectMqtt, Topics
from kinectsmarthome.service import KinectService, open_audio_for

log = logging.getLogger("kinect_gateway")


def main():
    p = cli.parser(__doc__)
    p.add_argument("--dry-run", action="store_true", help="nicht senden, nur ausgeben")
    p.add_argument("--json", action="store_true", help="bei --dry-run auch die JSON-Nachrichten")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")
    cfg = load_config(args.config or os.environ.get("KINECT_CONFIG"))
    m = cfg.get("mqtt", {})
    sensor = cfg["kinect"]["name"]
    enc = EventEncoder(Topics(m.get("base_topic", "kinect"), sensor))
    bus = None if args.dry_run else KinectMqtt.from_config(m, sensor)

    def on_events(events):
        for e in events:
            msgs = enc.encode(e)           # [(topic, payload, retained), ...]
            if bus is None:
                for topic, payload, retained in msgs:
                    if topic.endswith("/json") and not args.json:
                        continue
                    flag = "  (retained)" if retained else ""
                    print(f"t={e.t:6.2f}  {topic:<34} {payload}{flag}", flush=True)
            else:
                bus.send(msgs)
                v = e.value if e.value is not None else ""
                log.info("%-28s %s", e.key, v)

    with cli.open_source(args) as src:
        svc = KinectService(cfg, src, open_audio_for(args, cfg), on_events=on_events)
        log.info("Gateway läuft: %s, Skelett %s, Ton %s", src.name,
                 "an" if svc.pipeline.needs_skeleton else "aus",
                 "an" if svc.audio_pipeline else "aus")
        if bus is not None:
            t = bus.topics
            bus.on(t("set", "signal"), lambda topic, pl: svc.signal(pl.strip().lower()))
            bus.on(t("set", "tilt"), lambda topic, pl: svc.tilt(float(pl)))
            bus.on(t("set", "pause"), lambda topic, pl: svc.pause(pl.strip().upper() == "ON"))
            bus.start()
        svc.start()
        signal.signal(signal.SIGTERM, lambda *a: svc.stop())
        try:
            svc.join()
        except KeyboardInterrupt:
            svc.stop()
            svc.join(2)
        finally:
            if bus is not None:
                bus.stop()


if __name__ == "__main__":
    main()
