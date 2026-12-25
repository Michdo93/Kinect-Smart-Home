"""Tiefenbilder im gemeinsamen Speicher: Ringpuffer mit drei Plätzen und Seqlock (Kapitel 15).

Aufbau: Kopf (32 Byte) – Kennung "KSHM", Version, Höhe, Breite, Bytes je Pixel, Anzahl
Plätze, ab Byte 20 der zuletzt fertig geschriebene Platz – dann je Platz 16 Byte Metadaten
(Zähler, Zeit) und das Bild.
"""

from __future__ import annotations

import struct
import sys
import time
from multiprocessing import shared_memory
from typing import Optional, Tuple

import numpy as np

HEAD = 32
META = 16
MAGIC = b"KSHM"


def _open(name):
    """Bestehenden Bereich öffnen, ohne dass Python ihn beim Beenden entfernt."""
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    shm = shared_memory.SharedMemory(name=name)
    try:                                    # bis 3.12: beim Ressourcen-Tracker abmelden
        from multiprocessing import resource_tracker
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:                       # noqa: BLE001
        pass
    return shm


class DepthShm:
    def __init__(self, name="kinect_depth", shape=(480, 640), dtype=np.uint16, slots=3,
                 create=False):
        self.name = name
        self.dtype = np.dtype(dtype)
        if create:
            self.shape, self.slots = tuple(shape), slots
            size = HEAD + slots * (META + int(np.prod(shape)) * self.dtype.itemsize)
            try:
                old = _open(name)
                old.close()
                old.unlink()
            except FileNotFoundError:
                pass
            self.shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            struct.pack_into("<4sIIIIq", self.shm.buf, 0, MAGIC, 1, shape[0], shape[1],
                             self.dtype.itemsize, -1)
            struct.pack_into("<I", self.shm.buf, 28, slots)
        else:
            self.shm = _open(name)
            magic, ver, h, w, isz, last = struct.unpack_from("<4sIIIIq", self.shm.buf, 0)
            if magic != MAGIC:
                raise ValueError(f"{name}: kein Kinect-Speicherbereich")
            self.shape = (h, w)
            self.slots = struct.unpack_from("<I", self.shm.buf, 28)[0]
        self.creator = create
        self._next, self._seq = 0, 0
        self.retries = 0

    def _slot(self, k):
        n = int(np.prod(self.shape)) * self.dtype.itemsize
        off = HEAD + k * (META + n)
        meta = np.ndarray((2,), np.uint64, self.shm.buf, off)
        data = np.ndarray(self.shape, self.dtype, self.shm.buf, off + META)
        return meta, data

    def write(self, frame, t):                              # Hub
        k = self._next
        meta, data = self._slot(k)
        self._seq += 1
        meta[0] = 2 * self._seq - 1                         # ungerade: wird geschrieben
        data[:] = frame
        meta[1] = np.float64(t).view(np.uint64)
        meta[0] = 2 * self._seq                             # gerade: fertig
        struct.pack_into("<q", self.shm.buf, 20, k)         # last_slot im Kopf
        self._next = (k + 1) % self.slots

    def read(self, copy=True) -> Optional[Tuple[int, float, np.ndarray]]:   # Client
        for _ in range(10):
            k = struct.unpack_from("<q", self.shm.buf, 20)[0]
            if k < 0:
                return None                                 # noch nichts geschrieben
            meta, data = self._slot(k)
            s1 = int(meta[0])
            if s1 % 2:                                      # wird gerade beschrieben
                self.retries += 1
                continue
            t = float(meta[1:2].view(np.float64)[0])
            out = data.copy() if copy else data
            if int(meta[0]) != s1:                          # während des Kopierens überschrieben
                self.retries += 1
                continue
            return s1 // 2, t, out
        return None

    def wait_new(self, last_seq, timeout=1.0, poll=0.002):
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            r = self.read()
            if r is not None and r[0] != last_seq:
                return r
            time.sleep(poll)
        return None

    def close(self):
        self.shm.close()
        if self.creator:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass
