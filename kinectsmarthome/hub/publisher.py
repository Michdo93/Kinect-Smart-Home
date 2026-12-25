"""ZeroMQ PUB: senden, ohne auf langsame Abonnenten zu warten (Kapitel 15)."""

from __future__ import annotations

import time
from collections import defaultdict

import zmq

from .protocol import encode_array, encode_json


class HubPublisher:
    def __init__(self, endpoint="tcp://127.0.0.1:5555", hwm=4):
        self.sock = zmq.Context.instance().socket(zmq.PUB)
        self.sock.setsockopt(zmq.SNDHWM, hwm)          # je Abonnent höchstens 4 Nachrichten
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.bind(endpoint)
        self.endpoint = endpoint
        self.count = defaultdict(int)
        self.total = defaultdict(int)          # seit dem Start
        self.bytes = defaultdict(int)
        self.dropped = 0
        self._t0 = time.monotonic()

    def _send(self, topic, parts):
        try:
            self.sock.send_multipart(parts, flags=zmq.NOBLOCK)
            self.count[topic] += 1
            self.total[topic] += 1
            self.bytes[topic] += sum(len(p) for p in parts)
        except zmq.Again:
            self.dropped += 1

    def send_array(self, topic, arr, seq, t, codec="raw", extra=None):
        self._send(topic, encode_array(topic, arr, seq, t, codec, extra))

    def send_json(self, topic, obj):
        self._send(topic, encode_json(topic, obj))

    def stats(self, reset=True):
        dt = max(1e-6, time.monotonic() - self._t0)
        s = {k: (self.count[k] / dt, self.bytes[k] / dt / 1e6) for k in sorted(self.count)}
        if reset:
            self.count.clear()
            self.bytes.clear()
            self._t0 = time.monotonic()
        return s

    def close(self):
        self.sock.close()
