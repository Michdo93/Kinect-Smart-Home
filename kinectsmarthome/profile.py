"""Ereignisprofile für Ansatz B: welches Ereignis was in openHAB bewirkt (Kapitel 20).

actions:   Schlüssel "name:art", "name:art=wert", "name:*" oder "*:art"; Werte: eine Aktion oder
           eine Liste von Aktionen – command, toggle, update, feedback
variables: Platzhalter wie {raum}; dazu je Ereignis {name}, {kind}, {value}
watch:     Item -> {Zustand: LED-Signal} für den Rückkanal
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .events import Event


@dataclass(frozen=True)
class Op:
    kind: str            # "command" | "toggle" | "update" | "feedback"
    item: str            # bei feedback: Signalname
    value: str = ""

    def __str__(self):
        return f"{self.kind} {self.item} {self.value}".rstrip()


class _Fmt(dict):
    def __missing__(self, key):          # unbekannte Platzhalter stehen lassen
        return "{" + key + "}"


class Profile:
    def __init__(self, data: Dict[str, Any], path: Optional[Path] = None):
        self.name = str(data.get("name", "Profil"))
        self.path = path
        self.variables = {str(k): str(v) for k, v in (data.get("variables") or {}).items()}
        self.actions = {str(k): (v if isinstance(v, list) else [v])
                        for k, v in (data.get("actions") or {}).items()}
        self.watch = {str(k): {str(s): str(sig) for s, sig in (v or {}).items()}
                      for k, v in (data.get("watch") or {}).items()}

    @classmethod
    def load(cls, path) -> "Profile":
        p = Path(path)
        return cls(yaml.safe_load(p.read_text(encoding="utf-8")) or {}, p)

    def keys_for(self, e: Event) -> List[str]:
        """Der genaueste passende Schlüssel ("name:art=wert" vor "name:art") und dazu
        "name:*", falls vorhanden – beide werden ausgeführt."""
        out = []
        exact = [f"{e.name}:{e.kind}={e.value}"] if e.value not in (None, "") else []
        for k in exact + [f"{e.name}:{e.kind}"]:
            if k in self.actions:
                out.append(k)
                break
        for wild in (f"{e.name}:*", f"*:{e.kind}"):     # Platzhalter für Name oder Art
            if wild in self.actions:
                out.append(wild)
        return out

    def fill(self, text, e: Optional[Event] = None) -> str:
        values = _Fmt(self.variables)
        if e is not None:
            values.update(name=e.name, kind=e.kind, value="" if e.value is None else e.value)
        return str(text).format_map(values)

    def handle(self, e: Event) -> List[Op]:
        keys = self.keys_for(e)
        if not keys:
            return []
        ops: List[Op] = []
        for key in keys:
            for spec in self.actions[key]:
                ops += self._run(spec, e)
        return ops

    def _run(self, spec: dict, e: Event) -> List[Op]:
        if "command" in spec:
            return [Op("command", self.fill(spec["command"], e), self.fill(spec.get("value", ""), e))]
        if "toggle" in spec:
            return [Op("toggle", self.fill(spec["toggle"], e))]
        if "update" in spec:
            return [Op("update", self.fill(spec["update"], e), self.fill(spec.get("value", ""), e))]
        if "feedback" in spec:
            return [Op("feedback", str(spec["feedback"]))]
        raise ValueError(f"Unbekannte Aktion: {spec}")

    def signal_for(self, item: str, state: str) -> Optional[str]:
        return self.watch.get(item, {}).get(str(state))

    def targets(self) -> List[tuple]:
        """Alle Items, die das Profil anspricht: (Schlüssel, Art, Item, Wert)."""
        out = []
        for key, specs in self.actions.items():
            for spec in specs:
                for kind in ("command", "toggle", "update"):
                    if kind in spec:
                        out.append((key, kind, self.fill(spec[kind]), str(spec.get("value", ""))))
        for item in self.watch:
            out.append(("watch", "watch", item, ""))
        return out
