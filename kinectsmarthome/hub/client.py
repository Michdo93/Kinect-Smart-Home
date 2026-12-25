"""Clients des Hubs: Bilder und Ton abonnieren, LED und Motor schicken (Kapitel 16)."""

from __future__ import annotations

import json
from typing import Dict, Iterator

import zmq

from .protocol import decode_array


def command_endpoint(endpoint: str) -> str:
    """Befehle laufen auf dem Port nach dem Datenport: tcp://pi:5555 -> tcp://pi:5556."""
    host, port = endpoint.rsplit(":", 1)
    host = host.replace("0.0.0.0", "127.0.0.1").replace("*", "127.0.0.1")
    return f"{host}:{int(port) + 1}"


class HubClient:
    def __init__(self, endpoint, topics=("depth",), hwm=2, timeout_ms=None):
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.RCVHWM, hwm)          # nur wenige Nachrichten puffern
        self.sock.setsockopt(zmq.RCVBUF, 1 << 20)      # ... und auch im Kernel nur ca. 1 MB
        if timeout_ms is not None:
            self.sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.sock.connect(endpoint)
        for t in topics:
            self.sock.setsockopt(zmq.SUBSCRIBE, t.encode())
        self.endpoint = endpoint
        self.skipped = 0
        self.missed = 0
        self._last_seq: Dict[str, int] = {}

    def receive(self, block=True):
        """Eine Nachricht -> (Thema, Kopf, Array oder dict) oder None."""
        try:
            parts = self.sock.recv_multipart(0 if block else zmq.NOBLOCK)
        except zmq.Again:
            return None
        if parts[2]:
            topic, head, arr = decode_array(parts)
        else:
            topic, head, arr = parts[0].decode(), json.loads(parts[1]), None
        seq = head.get("seq")
        if seq is not None:
            last = self._last_seq.get(topic)
            if last is not None and seq > last + 1:
                self.missed += seq - last - 1          # unterwegs verworfen (High-Water-Mark)
            self._last_seq[topic] = seq
        return topic, head, arr

    def messages(self, newest=True) -> Iterator:
        while True:
            m = self.receive()                     # blockierend: das nächste Bild
            if m is None:
                return
            if not newest:
                yield m
                continue
            latest = {m[0]: m}
            for _ in range(200):                   # alles, was schon wartet, nicht blockierend
                more = self.receive(block=False)
                if more is None:
                    break
                if more[0] in latest:
                    self.skipped += 1              # älteres Bild desselben Themas übersprungen
                latest[more[0]] = more
            yield from latest.values()

    def close(self):
        self.sock.close(linger=0)


def send_command(endpoint, cmd: dict, timeout_ms=2000) -> dict:
    """Befehl an den Hub (REQ/REP, JSON), z. B. {"led": "red"} oder {"tilt": -10}."""
    s = zmq.Context.instance().socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, timeout_ms)
    s.setsockopt(zmq.LINGER, 0)
    s.connect(command_endpoint(endpoint))
    try:
        s.send_json(cmd)
        return s.recv_json()
    except zmq.Again:
        return {"ok": False, "fehler": "keine Antwort vom Hub"}
    finally:
        s.close()


class HubAudio:
    """Ton vom Hub als AudioChunk."""

    name = "hub"
    realtime = True

    def __init__(self, endpoint, timeout_ms=5000):
        self.client = HubClient(endpoint, ("audio",), hwm=64, timeout_ms=timeout_ms)
        self.script = None

    def chunks(self):
        from ..audio.source import AudioChunk
        for topic, head, arr in self.client.messages(newest=False):
            if topic == "audio":
                yield AudioChunk(arr, float(head["t"]), int(head.get("rate", 16000)))
