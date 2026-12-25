"""Sprachbefehle mit festem Wortschatz (Vosk) und Weckwort (Kapitel 13)."""

from __future__ import annotations

import json
from typing import List, Optional

import numpy as np

from ..events import Event


def to_pcm16(mono) -> bytes:
    return (np.clip(np.asarray(mono), -1, 1) * 32767).astype("<i2").tobytes()


class _Interpreter:
    def __init__(self, commands, wake=None, wake_window=5.0):
        self.commands = [c.lower() for c in commands]
        self.wake = wake.lower() if wake else None
        self.wake_window = wake_window
        self._woke_at: Optional[float] = None

    def interpret(self, text, t) -> List[Event]:
        out = []
        text = text.replace("[unk]", "").strip()
        if self.wake and text.startswith(self.wake):
            self._woke_at = t
            text = text[len(self.wake):].strip()
            if not text:
                return [Event("sprache", "wake", self.wake, t, "audio")]
        for cmd in self.commands:
            if text == cmd:
                if self.wake and (self._woke_at is None or t - self._woke_at > self.wake_window):
                    return [Event("sprache", "ignored", cmd, t, "audio")]
                self._woke_at = None
                out.append(Event("sprache", "command", cmd, t, "audio"))
        return out


class CommandRecognizer(_Interpreter):
    """Vosk mit Grammatik: nur die Befehle, das Weckwort und [unk] sind erlaubt."""

    def __init__(self, model_path, commands, wake=None, wake_window=5.0):
        super().__init__(commands, wake, wake_window)
        import vosk
        vosk.SetLogLevel(-1)
        words = self.commands + ([self.wake] if self.wake else []) + ["[unk]"]
        self.rec = vosk.KaldiRecognizer(vosk.Model(str(model_path)), 16000,
                                        json.dumps(words, ensure_ascii=False))

    def feed(self, mono, t):
        """Einen Block (float, mono) übergeben. Liefert Ereignisse, sobald ein Satz fertig ist."""
        if not self.rec.AcceptWaveform(to_pcm16(mono)):
            return []
        text = json.loads(self.rec.Result()).get("text", "").strip()
        return self.interpret(text, t)


class ScriptedRecognizer(_Interpreter):
    """Simulator: die Szene sagt, welcher Satz wann endet."""

    def __init__(self, script, commands, wake=None, wake_window=5.0, delay=0.0):
        super().__init__(commands, wake, wake_window)
        self.script = sorted(script, key=lambda s: s["t_end"])
        self.delay = delay
        self._i = 0

    def feed(self, mono, t):
        out = []
        while self._i < len(self.script) and self.script[self._i]["t_end"] + self.delay <= t:
            out += self.interpret(self.script[self._i]["text"].lower(), t)
            self._i += 1
        return out
