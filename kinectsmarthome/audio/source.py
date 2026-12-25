"""Tonquellen: Kinect-Mikrofon (ALSA), Simulator, WAV-Datei, Kinect-Hub (Kapitel 11)."""

from __future__ import annotations

import argparse
import queue
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from . import CHANNELS, RATE

AUDIO_HELP = """Ton:
  --sim audio                 Geräusche einer Simulator-Szene
  --wav output/aufnahme.wav   eine Mehrkanal-Aufnahme abspielen
  --hub tcp://pi:5555         Ton vom Kinect-Hub (Kapitel 15)
  (nichts)                    das Kinect-Mikrofon über ALSA
"""
INT32 = 2 ** 31


@dataclass
class AudioChunk:
    data: np.ndarray            # (n, 4), int32 wie vom Gerät oder float32 −1 … 1
    t: float                    # Zeit des ersten Abtastwerts (s)
    rate: int = RATE

    def as_float(self) -> np.ndarray:
        if self.data.dtype.kind == "f":
            return self.data.astype(np.float32, copy=False)
        return (self.data.astype(np.float64) / INT32).astype(np.float32)

    @property
    def duration(self) -> float:
        return len(self.data) / self.rate


def find_device(name="Kinect"):
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d["max_input_channels"] >= CHANNELS:
            return i, d
    return None, None


class AlsaAudio:
    """Das Mikrofon-Array über sounddevice/PortAudio, int32, 4 Kanäle, 16 kHz."""

    name = "kinect-mikrofon"
    realtime = True

    def __init__(self, device="Kinect", blocksize=1024):
        import sounddevice as sd
        self.sd = sd
        if isinstance(device, str):
            idx, _ = find_device(device)
            if idx is None:
                raise RuntimeError(f"kein Aufnahmegerät mit „{device}“ und 4 Kanälen – "
                                   "11-audio/geraete.py")
            device = idx
        self.device, self.blocksize = device, blocksize
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=64)
        self.overflows = 0
        self.stream = None

    def chunks(self) -> Iterator[AudioChunk]:
        def cb(indata, frames, t, status):
            if status.input_overflow:
                self.overflows += 1                    # Programm zu langsam: Ton ging verloren
            try:
                self._q.put_nowait(indata.copy())
            except queue.Full:
                self.overflows += 1

        self.stream = self.sd.InputStream(device=self.device, channels=4, samplerate=16000,
                                          dtype="int32", blocksize=self.blocksize, callback=cb)
        n = 0
        with self.stream:
            while True:
                data = self._q.get()
                yield AudioChunk(data, n / RATE)
                n += len(data)


class SimAudio:
    name = "simulator"

    def __init__(self, scene, fast=False, blocksize=1024, start=0.0, until=None, loop=False):
        from ..sim.scene import load_scene
        from .sim_audio import render_scene_audio, speech_script
        self.scene = load_scene(scene) if isinstance(scene, str) else scene
        self.realtime = not fast
        self.blocksize = blocksize
        self.signal = render_scene_audio(self.scene)
        self.script = speech_script(self.scene)
        self.start = start
        self.until = self.scene.duration if until is None else until
        self.loop = loop

    def chunks(self) -> Iterator[AudioChunk]:
        n0 = int(self.start * RATE)
        n1 = min(len(self.signal), int(self.until * RATE))
        t_wall = time.monotonic()
        while True:
            for i in range(n0, n1, self.blocksize):
                blk = self.signal[i:i + self.blocksize]
                if len(blk) < self.blocksize:
                    break
                if self.realtime:
                    t_wall += self.blocksize / RATE
                    wait = t_wall - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                yield AudioChunk(blk, i / RATE)
            if not self.loop:
                return
            n0 = 0


class WavAudio:
    name = "wav"

    def __init__(self, path, fast=True, blocksize=1024):
        self.path = Path(path)
        with wave.open(str(self.path), "rb") as w:
            ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
        if rate != RATE:
            raise ValueError(f"{path}: {rate} Hz, erwartet {RATE}")
        dtype = {2: np.int16, 4: np.int32}[width]
        data = np.frombuffer(raw, dtype=dtype).reshape(-1, ch)
        if width == 2:
            data = data.astype(np.int32) << 16
        self.signal = data
        self.realtime = not fast
        self.blocksize = blocksize
        self.script = []

    def chunks(self) -> Iterator[AudioChunk]:
        t_wall = time.monotonic()
        for i in range(0, len(self.signal) - self.blocksize + 1, self.blocksize):
            if self.realtime:
                t_wall += self.blocksize / RATE
                wait = t_wall - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            yield AudioChunk(self.signal[i:i + self.blocksize], i / RATE)


def write_wav(path, data_float, rate=RATE):
    """(n, k) float −1 … 1 -> WAV mit 32 Bit je Abtastwert."""
    x = np.atleast_2d(np.asarray(data_float, dtype=np.float64).T).T
    pcm = np.clip(x * (INT32 - 1), -INT32, INT32 - 1).astype("<i4")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(4)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def add_audio_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("Ton")
    g.add_argument("--sim", metavar="SZENE", help="Geräusche einer Simulator-Szene")
    g.add_argument("--wav", metavar="DATEI", help="Mehrkanal-Aufnahme abspielen")
    g.add_argument("--hub", metavar="ADRESSE", help="Ton vom Kinect-Hub")
    g.add_argument("--echtzeit", action="store_true",
                   help="Simulator/WAV in Echtzeit statt so schnell wie möglich")
    g.add_argument("--config", metavar="DATEI")
    return g


def audio_parser(description) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, epilog=AUDIO_HELP,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_audio_args(p)
    return p


def open_audio(args, **kw):
    fast = not getattr(args, "echtzeit", False)
    if getattr(args, "sim", None):
        return SimAudio(args.sim, fast=fast, **kw)
    if getattr(args, "wav", None):
        return WavAudio(args.wav, fast=fast)
    if getattr(args, "hub", None):
        from ..hub.client import HubAudio
        return HubAudio(args.hub)
    try:
        from ..config import load_config
        cfg = load_config(getattr(args, "config", None))
        return AlsaAudio(cfg["audio"].get("geraet", "Kinect"))
    except OSError as exc:
        sys.exit(f"PortAudio fehlt ({exc}) – sudo apt install libportaudio2")
