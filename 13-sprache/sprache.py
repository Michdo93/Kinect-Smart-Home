"""Sprachbefehle erkennen – mit Richtung, auf Wunsch mit Weckwort und Beamforming (Kapitel 13)."""

from collections import deque

import numpy as np

from kinectsmarthome.audio.beamform import delay_and_sum
from kinectsmarthome.audio.doa import DoaEstimator
from kinectsmarthome.audio.features import level_dbfs
from kinectsmarthome.audio.source import audio_parser, open_audio
from kinectsmarthome.audio.speech import CommandRecognizer, ScriptedRecognizer
from kinectsmarthome.config import load_config, repo_path

DEFAULT = ["licht an", "licht aus", "gute nacht"]


def main():
    p = audio_parser(__doc__)
    p.add_argument("--befehle", nargs="+", help="Wortschatz (Standard aus config.yaml)")
    p.add_argument("--weckwort")
    p.add_argument("--beam", action="store_true", help="in Richtung des Sprechers hinhören")
    p.add_argument("--schwelle", type=float, default=-42.0, help="dBFS für die Richtung")
    args = p.parse_args()
    cfg = load_config(args.config)
    sc = cfg["audio"].get("sprache", {}) or {}
    commands = args.befehle or sc.get("befehle") or DEFAULT
    wake = args.weckwort if args.weckwort is not None else None
    src = open_audio(args)
    if getattr(src, "script", None) is not None and args.sim:
        rec = ScriptedRecognizer(src.script, commands, wake)
    else:
        rec = CommandRecognizer(repo_path(sc.get("modell", "models/vosk-model-small-de-0.15")),
                                commands, wake)
    print("Wortschatz: " + ", ".join(commands) + (f"   Weckwort: {wake}" if wake else ""))
    doa = DoaEstimator()
    hist = deque(maxlen=8)                    # 8 Blöcke à 64 ms ≈ 0,5 s
    direction = None
    for ch in src.chunks():
        x = ch.as_float().astype(np.float64)
        hist.append(x)
        seg = np.concatenate(hist)
        if len(hist) == hist.maxlen and level_dbfs(seg.mean(axis=1)) > args.schwelle:
            direction, _ = doa.estimate(seg)
        mono = delay_and_sum(x, direction) if (args.beam and direction is not None) else x.mean(axis=1)
        for e in rec.feed(mono, ch.t + ch.duration):
            where = f"   aus Richtung {direction:+.0f}°" if direction is not None else ""
            print(f"t={e.t:5.2f} s  {e.key}{where}")


if __name__ == "__main__":
    main()
