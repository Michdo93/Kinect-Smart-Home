"""Der Kinect-Hub: öffnet die Kinect einmal und verteilt Tiefe, Farbe, Ton und Bewegung
per ZeroMQ und Shared Memory; nimmt LED- und Motorbefehle an (Kapitel 15)."""

import logging
import queue
import threading
import time

import zmq

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.hub.client import command_endpoint
from kinectsmarthome.hub.publisher import HubPublisher
from kinectsmarthome.hub.shm import DepthShm

log = logging.getLogger("hub")


def parse_codecs(items, default):
    out = dict(default)
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = v
    return out


def audio_thread(src, q, stop):
    """Ton in einem eigenen Thread – er wartet nie auf ein Bild."""
    try:
        for ch in src.audio_chunks():
            if stop.is_set():
                break
            try:
                q.put_nowait(ch)
            except queue.Full:
                pass
    except Exception as exc:                   # noqa: BLE001 – kein Mikrofon: ohne Ton weiter
        log.warning("Ton nicht verfügbar: %s", exc)


def main():
    p = cli.parser(__doc__)
    p.add_argument("--adresse", help="z. B. tcp://0.0.0.0:5555 (Standard aus config.yaml)")
    p.add_argument("--kodierung", nargs="+", metavar="THEMA=KODIERUNG",
                   help="depth=raw|zlib|png, video=raw|jpeg|png|zlib")
    p.add_argument("--ohne-ton", action="store_true")
    p.add_argument("--ohne-shm", action="store_true")
    p.add_argument("--statistik", type=float, default=10.0, help="alle … Sekunden")
    p.add_argument("--sekunden", type=float, help="nach … Sekunden beenden")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")
    cfg = load_config(args.config)
    hc = cfg["hub"]
    endpoint = args.adresse or hc.get("adresse", "tcp://127.0.0.1:5555")
    codecs = parse_codecs(args.kodierung, hc.get("kodierung", {"depth": "raw", "video": "raw"}))
    pub = HubPublisher(endpoint)
    rep = zmq.Context.instance().socket(zmq.REP)
    host, port = endpoint.rsplit(":", 1)
    rep.bind(f"{host}:{int(port) + 1}")              # Befehle: Port nach dem Datenport
    log.info("Hub sendet auf %s", endpoint)
    kw = {"loop": True} if args.sim else {}
    shm = None
    with cli.open_source(args, **kw) as src:
        if not args.ohne_shm and hc.get("shm", True) is not False:
            shm = DepthShm(hc.get("shm") if isinstance(hc.get("shm"), str) else "kinect_depth",
                           create=True)
        log.info("Quelle: %s, Befehle auf %s, Shared Memory: %s", src.name,
                 command_endpoint(endpoint), shm.name if shm else "aus")
        aq, stop = queue.Queue(maxsize=64), threading.Event()
        if not args.ohne_ton:
            threading.Thread(target=audio_thread, args=(src, aq, stop), daemon=True).start()
            log.info("Ton läuft (16000 Hz)")
        t_stat = t_motion = t_start = time.monotonic()
        a_seq = 0
        try:
            for b in src.bundles():
                now = time.monotonic()
                d = b.depth
                if shm:
                    shm.write(d.data, d.t)
                pub.send_array("depth", d.data, d.seq, d.t, codecs.get("depth", "raw"))
                if b.video is not None:
                    pub.send_array("video", b.video.data, b.video.seq, b.video.t,
                                   codecs.get("video", "raw"), {"kind": b.video.kind})
                if now - t_motion >= 0.2:
                    t_motion = now
                    m = src.motion() or b.motion
                    if m is not None:
                        pub.send_json("motion", {"t": b.t, "seq": d.seq, "accel": list(map(float, m.accel)),
                                                 "tilt": float(m.tilt_deg), "led": m.led})
                while True:                           # Ton aus dem Thread senden
                    try:
                        ch = aq.get_nowait()
                    except queue.Empty:
                        break
                    a_seq += 1
                    pub.send_array("audio", ch.data, a_seq, ch.t, "raw", {"rate": ch.rate})
                while True:                           # Befehle, ohne zu warten
                    try:
                        cmd = rep.recv_json(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    log.info("Befehl: %s", cmd)
                    if "led" in cmd:
                        src.set_led(cmd["led"])
                    if "tilt" in cmd:
                        src.set_tilt(float(cmd["tilt"]))
                    rep.send_json({"ok": True, "gesendet": dict(sorted(pub.total.items()))})
                if now - t_stat >= args.statistik:
                    t_stat = now
                    st = pub.stats()
                    log.info("Statistik: " + ", ".join(f"{k} {r:.1f}/s {mb:.1f} MB/s"
                                                     for k, (r, mb) in st.items()))
                if args.sekunden and now - t_start >= args.sekunden:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            if shm:
                shm.close()
            pub.close()
            rep.close(linger=0)


if __name__ == "__main__":
    main()
