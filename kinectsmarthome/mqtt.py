"""Ansatz A: Ereignisse über MQTT an openHAB (paho-mqtt ≥ 2.0, Kapitel 19).

kinect/<name>/status         online | offline         retained, Last Will
kinect/<name>/event          name:art (bei Text name:art=text)
kinect/<name>/json           Ereignis als JSON (Wert, Person, Zeit, Richtung)
kinect/<name>/state/<x>      letzter Zustand, retained
kinect/<name>/set/signal     LED-Signal       (openHAB -> Kinect)
kinect/<name>/set/tilt       Neigung in Grad
kinect/<name>/set/pause      ON | OFF
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from .events import Event

log = logging.getLogger("kinectmqtt")

Message = Tuple[str, str, bool]          # (Topic, Payload, retained)


class Topics:
    def __init__(self, base="kinect", sensor="wohnzimmer"):
        self.base, self.sensor = base.rstrip("/"), sensor

    def __call__(self, *parts) -> str:
        return "/".join([self.base, self.sensor, *parts])


class EventEncoder:
    """Ereignis -> MQTT-Nachrichten (ohne Netzwerk, testbar)."""

    def __init__(self, topics: Topics):
        self.t = topics

    @staticmethod
    def state_of(e: Event) -> Optional[Tuple[str, str]]:
        """Welcher Zustand folgt aus dem Ereignis? (Name, Wert) oder None."""
        if e.module == "hotspot" and e.kind in ("enter", "leave"):
            return e.name, "ON" if e.kind == "enter" else "OFF"
        if e.name == "haltung":
            return "haltung", e.kind
        if e.name == "personen":
            return "personen", str(e.value)
        if e.name == "dimmen":
            return "dimmen", "ON" if e.kind == "start" else str(e.value)
        if e.name == "finger" and e.kind == "count":
            return "finger", str(e.value)
        if e.module == "exercise" and e.kind in ("count", "reset"):
            return e.name, str(e.value)
        if e.name == "pause":
            return "pause", "ON" if e.kind == "on" else "OFF"
        return None

    def encode(self, e: Event) -> List[Message]:
        out: List[Message] = []
        st = self.state_of(e)
        if st:
            out.append((self.t("state", st[0]), st[1], True))
        out.append((self.t("event"), e.key, False))
        out.append((self.t("json"), json.dumps(e.to_dict(), ensure_ascii=False), False))
        return out


class KinectMqtt:
    """Verbindung zum Broker mit Last Will, Reconnect und Rückkanal-Abo."""

    def __init__(self, sensor, host="localhost", port=1883, username=None, password=None,
                 base_topic="kinect", client_id=None, tls=False):
        import paho.mqtt.client as mqtt
        self.topics = Topics(base_topic, sensor)
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=client_id or f"kinect-{sensor}")
        if username:
            self.client.username_pw_set(username, password)
        if tls:
            self.client.tls_set()
        self.status_topic = self.topics("status")
        self.client.will_set(self.status_topic, "offline", qos=1, retain=True)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        self._host, self._port = host, port
        self._retained: Dict[str, str] = {}
        self._handlers: List[Tuple[str, Callable[[str, str], None]]] = []

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], sensor: str) -> "KinectMqtt":
        return cls(sensor, cfg.get("host", "localhost"), int(cfg.get("port", 1883)),
                   cfg.get("benutzer") or cfg.get("username"),
                   cfg.get("passwort") or cfg.get("password"),
                   cfg.get("base_topic", "kinect"), cfg.get("client_id"),
                   bool(cfg.get("tls", False)))

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            log.info("MQTT verbunden")
            client.publish(self.status_topic, "online", qos=1, retain=True)
            for topic, payload in self._retained.items():       # Zustände erneuern
                client.publish(topic, payload, qos=0, retain=True)
            for pattern, _ in self._handlers:
                client.subscribe(pattern, qos=1)
        else:
            log.error("MQTT-Verbindung abgelehnt: %s", reason_code)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        if not getattr(self, "_stopping", False):
            log.warning("MQTT getrennt (%s) – automatischer Reconnect", reason_code)

    def _on_message(self, client, userdata, msg):
        import paho.mqtt.client as mqtt
        payload = msg.payload.decode("utf-8", "replace").strip()
        for pattern, handler in self._handlers:
            if mqtt.topic_matches_sub(pattern, msg.topic):
                try:
                    handler(msg.topic, payload)
                except Exception:  # Fehler im Rückkanal dürfen das Gateway nicht beenden
                    log.exception("Fehler beim Verarbeiten von %s", msg.topic)

    def on(self, pattern, handler):
        self._handlers.append((pattern, handler))
        if self.client.is_connected():
            self.client.subscribe(pattern, qos=1)

    def start(self) -> "KinectMqtt":
        import socket
        try:
            socket.create_connection((self._host, self._port), timeout=2).close()
        except OSError:
            log.warning("MQTT-Broker %s:%d nicht erreichbar – neuer Versuch läuft im Hintergrund",
                        self._host, self._port)
        self.client.connect_async(self._host, self._port, keepalive=30)
        self.client.loop_start()
        return self

    def stop(self):
        self._stopping = True
        self.client.publish(self.status_topic, "offline", qos=1, retain=True)
        self.client.loop_stop()
        self.client.disconnect()

    def send(self, messages: List[Message]):
        for topic, payload, retain in messages:
            if retain:
                self._retained[topic] = payload
            self.client.publish(topic, payload, qos=0, retain=retain)
