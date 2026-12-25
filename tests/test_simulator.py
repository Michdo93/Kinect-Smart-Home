"""Tests mit dem Simulator: Skelett gegen die Wahrheit, Gesten, Hotspots, Ton."""

import numpy as np
import pytest

from kinectsmarthome.config import load_config
from kinectsmarthome.sources.sim_source import SimSource


def test_skelett_naeher_als_4_cm():
    from kinectsmarthome.skeleton import SkeletonTracker
    src = SimSource("wohnzimmer", fast=True, until=5.0)
    tr = SkeletonTracker(src.scene.camera())
    for b in src.bundles():
        sks = tr.update(b)
    err = np.linalg.norm(sks[0].room - b.truth["joints"]["michael"], axis=1)
    assert np.median(err) < 0.04


def test_gesten_im_wohnzimmer():
    from kinectsmarthome.gestures import GestureRecognizer
    from kinectsmarthome.posture import PostureTracker
    from kinectsmarthome.skeleton import SkeletonTracker
    src = SimSource("wohnzimmer", fast=True)
    tr, gr, po = SkeletonTracker(src.scene.camera()), GestureRecognizer(), PostureTracker()
    keys = []
    for b in src.bundles():
        sks = tr.update(b)
        keys += [str(e) for e in po.update(sks, b.t) + gr.update(sks, b.t) if e.kind != "level"]
    assert keys == ["haltung:standing", "dimmen:start", "dimmen:end", "wischen:right",
                    "kreis:cw", "haltung:sitting"]


def test_ton_richtung_und_klatschen():
    from kinectsmarthome.audio.source import SimAudio
    from kinectsmarthome.pipeline import AudioPipeline
    cfg = load_config(None)
    cfg["audio"]["sprache"] = {}
    src = SimAudio("audio", fast=True)
    ap = AudioPipeline(cfg)
    ev = [e for ch in src.chunks() for e in ap.process(ch)]
    got = [(str(e), e.extra.get("richtung")) for e in ev]
    assert ("klatschen:double", 0) in got
    assert ("klopfen:single", 60) in got
    assert ("klatschen:single", -30) in got


def test_hotspots_im_abend():
    import yaml
    from kinectsmarthome.config import ROOT
    from kinectsmarthome.hotspots import HotspotDetector
    cfg = yaml.safe_load((ROOT / "sim/config/abend.yaml").read_text(encoding="utf-8"))
    src = SimSource("abend", fast=True, until=6.0)
    det = HotspotDetector.from_config(cfg, src.scene.camera())
    learn, ev = [], []
    for b in src.bundles():
        if len(learn) < 15:
            learn.append(b.depth.data)
            if len(learn) == 15:
                det.learn(learn)
            continue
        ev += [str(e) for e in det.process(b.depth.data, b.t)]
    assert ev == ["tuer_schalter:enter", "tuer_schalter:leave"]
