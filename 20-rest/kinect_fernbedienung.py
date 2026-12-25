"""Ansatz B: Kinect-Ereignisse direkt an die REST-API von openHAB – nach einem Profil
(Kapitel 20); mit --mqtt zusätzlich alle Ereignisse an MQTT (Hybrid, Kapitel 21)."""

import asyncio
import logging
import os
from pathlib import Path

from kinectsmarthome import cli
from kinectsmarthome.config import load_config, repo_path
from kinectsmarthome.profile import Profile
from kinectsmarthome.rest import OpenHABSender
from kinectsmarthome.runtime import Executor, setup_logging
from kinectsmarthome.service import KinectService, open_audio_for

log = logging.getLogger("kinect_fernbedienung")


async def rueckkanal(sender, profile, svc):
    async for item, state in sender.watch_states(profile.watch):
        sig = profile.signal_for(item, state)
        if sig:
            log.info("LED %-7s (%s = %s)", sig, item, state)
            svc.signal(sig)


async def run(args, cfg, profile):
    oh = dict(cfg["openhab"])
    if args.url:
        oh["url"] = args.url
    loop = asyncio.get_running_loop()
    bus = enc = None
    if args.mqtt:
        from kinectsmarthome.mqtt import EventEncoder, KinectMqtt, Topics
        m, sensor = cfg.get("mqtt", {}), cfg["kinect"]["name"]
        enc = EventEncoder(Topics(m.get("base_topic", "kinect"), sensor))
        bus = KinectMqtt.from_config(m, sensor).start()
    async with OpenHABSender.from_config(oh) as sender:
        with cli.open_source(args) as src:
            svc = KinectService(cfg, src, open_audio_for(args, cfg))
            ex = Executor(sender, feedback=svc.signal).start()

            def handle(events):                     # läuft im asyncio-Thread
                for e in events:
                    if bus is not None:
                        bus.send(enc.encode(e))     # Hybrid: alles auch an MQTT
                    ops = profile.handle(e)
                    if ops:
                        log.info("%-32s -> %d Aktion(en)", e.key, len(ops))
                    ex.submit(ops)

            svc.on_events = lambda ev: loop.call_soon_threadsafe(handle, ev)
            watcher = None
            if profile.watch:
                log.info("Rückkanal: beobachte %s", ", ".join(profile.watch))
                watcher = asyncio.create_task(rueckkanal(sender, profile, svc))
            svc.start()
            try:
                await loop.run_in_executor(None, svc.join)
            except asyncio.CancelledError:
                svc.stop()
            await asyncio.sleep(0.2)                 # letzte Ereignisse aus dem Thread
            await ex.drain()
            log.info("%d Befehle gesendet", len(ex.done))
            if watcher:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            await ex.stop()
    if bus is not None:
        bus.stop()


def main():
    p = cli.parser(__doc__)
    p.add_argument("--url", help="openHAB-Adresse (überschreibt config.yaml)")
    p.add_argument("--profil", help="Ereignisprofil (Standard: profile aus config.yaml)")
    p.add_argument("--mqtt", action="store_true", help="zusätzlich alles an MQTT (Hybrid)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    setup_logging(args.verbose)
    cfg = load_config(args.config or os.environ.get("KINECT_CONFIG"))
    prof_path = repo_path(args.profil or cfg.get("profile") or "20-rest/profile/wohnzimmer.yaml")
    profile = Profile.load(prof_path)
    log.info("Profil: %s (%s, %d Einträge)", profile.name, Path(prof_path).name,
             len(profile.actions))
    try:
        asyncio.run(run(args, cfg, profile))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
