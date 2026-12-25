"""Ereignisse: das gemeinsame Ergebnis aller Auswertungen (Kapitel 10)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class Event:
    name: str                       # Hotspot, Geste, …    z. B. "wischen"
    kind: str                       # enter, right, level, …        "right"
    value: Optional[Any] = None     # Zahl (Prozent, Anzahl) oder Text
    t: float = 0.0
    module: str = ""                # hotspot | gesture | posture | exercise | audio | …
    person: Optional[int] = None    # Skelett-Nummer, falls bekannt
    extra: Dict[str, Any] = field(default_factory=dict)

    def __str__(self):
        return f"{self.name}:{self.kind}"           # "wischen:right"

    @property
    def key(self) -> str:
        """Schlüssel für Profile: Textwerte gehören dazu ("sprache:command=licht an")."""
        if isinstance(self.value, str) and self.value:
            return f"{self.name}:{self.kind}={self.value}"
        return str(self)

    def label(self) -> str:
        """Kurzform für Ausgaben: wischen:right=0.56, dimmen:end=80."""
        if self.value is None or self.value == "":
            return str(self)
        v = self.value
        if isinstance(v, float):
            v = f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}"
        return f"{self}={v}"

    def to_dict(self) -> Dict[str, Any]:
        d = {"name": self.name, "kind": self.kind, "module": self.module,
             "t": round(self.t, 3), "value": self.value}
        if self.person is not None:
            d["person"] = self.person
        d.update(self.extra)
        return d
