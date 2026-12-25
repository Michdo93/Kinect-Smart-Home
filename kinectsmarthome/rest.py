"""
rest.py – Ansatz B: direkte Item-Steuerung über die openHAB-REST-API (Kapitel 20)
          mit python-openhab-rest-client (AsyncOpenHABClient, AsyncItems, AsyncEvents).

OpenHABSender ergänzt den Client um das, was bei der Kinect-Steuerung wichtig ist:
  * nur senden, wenn sich der Wert geändert hat (sonst Befehlsflut, z. B. beim Dimmen)
  * Mindestabstand pro Item (z. B. Hue-Bridge verträgt nur ~10 Befehle/s)
  * Fehler protokollieren statt das Programm zu beenden
  * watch_states(): Rückkanal über Server-Sent Events (SSE)

Authentifizierung bevorzugt per API-Token (openHAB-UI -> Profil -> API-Tokens).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator, Dict, Iterable, Optional, Tuple

from openhab import AsyncEvents, AsyncItems, AsyncOpenHABClient, aiterSSEEvents

log = logging.getLogger("kinectrest")


class OpenHABSender:
    def __init__(self, url: str, token: Optional[str] = None,
                 username: Optional[str] = None, password: Optional[str] = None,
                 min_interval: float = 0.1):
        self.client = AsyncOpenHABClient(url=url, username=username, password=password, token=token)
        self.items: Optional[AsyncItems] = None
        self.min_interval = min_interval
        self._last: Dict[str, str] = {}
        self._time: Dict[str, float] = {}

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "OpenHABSender":
        return cls(url=cfg["url"], token=cfg.get("token"), username=cfg.get("username"),
                   password=cfg.get("password"), min_interval=float(cfg.get("min_interval", 0.1)))

    async def __aenter__(self) -> "OpenHABSender":
        await self.client.__aenter__()
        if not self.client.isLoggedIn:
            log.warning("openHAB unter %s nicht erreichbar oder Login fehlgeschlagen", self.client.url)
        self.items = AsyncItems(self.client)
        return self

    async def __aexit__(self, *exc) -> None:
        await self.client.__aexit__(*exc)

    # -- Senden --------------------------------------------------------------
    async def send(self, item: str, command: Any, force: bool = False) -> bool:
        """sendCommand mit Duplikat- und Ratenfilter. True = gesendet."""
        value = str(command)
        now = time.monotonic()
        if not force:
            if self._last.get(item) == value:
                return False
            if now - self._time.get(item, 0.0) < self.min_interval:
                return False
        self._last[item] = value
        self._time[item] = now
        try:
            res = await self.items.sendCommand(item, value)
        except Exception as exc:  # Netzwerkfehler, Timeout ...
            log.error("sendCommand %s=%s fehlgeschlagen: %s", item, value, exc)
            self._last.pop(item, None)
            return False
        if isinstance(res, dict) and "error" in res:
            log.error("sendCommand %s=%s: %s", item, value, res["error"])
            return False
        return True

    async def update(self, item: str, state: Any) -> None:
        """postUpdate – Zustand setzen ohne Befehl an das Gerät."""
        res = await self.items.postUpdate(item, str(state))
        if isinstance(res, dict) and "error" in res:
            log.error("postUpdate %s=%s: %s", item, state, res["error"])

    async def state(self, item: str) -> Optional[str]:
        res = await self.items.getItemState(item)
        if isinstance(res, str):
            return res.strip()
        log.warning("Zustand von %s nicht lesbar: %s", item, res)
        return None

    async def toggle(self, item: str) -> Optional[str]:
        """Switch umschalten: Zustand lesen, Gegenteil senden. Liefert den neuen Befehl."""
        state = await self.state(item)
        value = "OFF" if state == "ON" else "ON"
        await self.send(item, value, force=True)
        return value

    def forget(self, item: Optional[str] = None) -> None:
        """Duplikatfilter zurücksetzen (z. B. wenn der Zustand extern geändert wurde)."""
        if item is None:
            self._last.clear()
        else:
            self._last.pop(item, None)

    # -- Rückkanal -----------------------------------------------------------
    async def watch_states(self, item_names: Iterable[str]) -> AsyncIterator[Tuple[str, str]]:
        """
        Liefert (Item, neuer Zustand) über SSE /rest/events.
        AsyncEvents öffnet den Eventstream, aiterSSEEvents zerlegt ihn in Ereignisse
        (die Nutzlast ist bereits dekodiert). Bricht die Verbindung ab, wird
        nach 3 s neu verbunden.
        """
        topics = ",".join(f"openhab/items/{n}/statechanged" for n in item_names)
        events = AsyncEvents(self.client)
        while True:
            stream = await events.getEvents(topics)
            if isinstance(stream, dict):
                log.warning("SSE nicht verfügbar (%s) – neuer Versuch in 3 s",
                            stream["error"])
                await asyncio.sleep(3)
                continue
            try:
                async for event in aiterSSEEvents(stream):
                    item = event["topic"].split("/")[2]
                    yield item, str(event["payload"].get("value"))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("SSE unterbrochen (%s) – neuer Versuch in 3 s", exc)
            finally:
                stream.close()
            await asyncio.sleep(3)
