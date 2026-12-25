"""Logging und der Executor für Ansatz B: Profil-Aktionen gegen openHAB ausführen (Kapitel 20).

Die Kinect-Schleife wartet nie auf das Netzwerk: Sie legt Operationen nur in eine
Warteschlange; gesendet wird in einem eigenen asyncio-Task.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Callable, List, Optional

from .profile import Op

log = logging.getLogger("kinectruntime")


def setup_logging(verbose=False):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(levelname)-5s %(name)s: %(message)s")


class Executor:
    """sender braucht send(item, value, force), update(item, value) und toggle(item)."""

    def __init__(self, sender, feedback: Optional[Callable[[str], None]] = None):
        self.sender = sender
        self.feedback = feedback
        self.queue: asyncio.Queue = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None
        self.done: List[Op] = []

    def submit(self, ops: List[Op]):
        for op in ops:
            self.queue.put_nowait(op)

    async def _run(self):
        while True:
            op: Op = await self.queue.get()
            try:
                if op.kind == "toggle":
                    new = await self.sender.toggle(op.item)
                    log.info("%-40s -> %s (umgeschaltet)", op.item, new)
                elif op.kind == "update":
                    await self.sender.update(op.item, op.value)
                    log.info("%-40s := %s", op.item, op.value)
                elif op.kind == "feedback":
                    if self.feedback:
                        self.feedback(op.item)
                    log.info("%-40s ~> Signal %s", "LED", op.item)
                else:
                    await self.sender.send(op.item, op.value, force=True)
                    log.info("%-40s -> %s", op.item, op.value)
                self.done.append(op)
            except Exception as exc:                  # noqa: BLE001
                log.error("Aktion %s fehlgeschlagen: %s", op, exc)
            finally:
                self.queue.task_done()

    def start(self) -> "Executor":
        self._task = asyncio.create_task(self._run())
        return self

    async def drain(self, timeout=5.0):
        try:
            await asyncio.wait_for(self.queue.join(), timeout)
        except asyncio.TimeoutError:
            log.warning("Nicht alle Aktionen ausgeführt")

    async def stop(self):
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
