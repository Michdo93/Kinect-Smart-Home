"""Tests: Tiefe, Kamera, Raumlage, RANSAC, DTW, Shared Memory, Profil."""

import threading

import numpy as np
import pytest

from kinectsmarthome.camera import KINECT_V1
from kinectsmarthome.depth import measure, mm_to_raw, raw_to_mm, step_mm
from kinectsmarthome.dtw import dtw_distance, dtw_distance_loops
from kinectsmarthome.events import Event
from kinectsmarthome.geometry import RoomTransform, accel_for, fit_floor, tilt_from_accel
from kinectsmarthome.profile import Profile


def test_raw_mm_umkehrbar():
    z = np.array([600.0, 1000.0, 2500.0, 4000.0])
    assert np.allclose(raw_to_mm(mm_to_raw(z)), z)
    assert step_mm(3000) == pytest.approx(25.65)


def test_measure_ignoriert_nullen():
    d = np.zeros((480, 640), np.uint16)
    d[230:251, 310:331] = 1500
    d[240, 320] = 0
    m = measure(d)
    assert m.distance_mm == 1500 and m.ok and m.n == 21 * 21 - 1


def test_lochkamera_hin_und_zurueck():
    p = KINECT_V1.backproject(100, 50, 2.0)
    u, v = KINECT_V1.project(p)
    assert (u, v) == pytest.approx((100, 50))


def test_raumlage_und_sensor():
    r = RoomTransform.from_tilt(2.0, -22.0, 1.5)
    p = np.array([0.3, -0.2, 3.0])
    assert np.allclose(r.to_camera(r.to_room(p)), p)
    assert tilt_from_accel(accel_for(-10, 3)) == pytest.approx((-10, 3))


def test_boden_mit_ransac():
    r = RoomTransform.from_tilt(2.0, -22.0, 1.0)
    rng = np.random.default_rng(0)
    floor = np.c_[rng.uniform(-2, 2, 2000), np.zeros(2000), rng.uniform(1, 5, 2000)]
    wall = np.c_[rng.uniform(-2, 2, 1000), rng.uniform(0, 2.5, 1000), np.full(1000, 5.0)]
    room, inl = fit_floor(r.to_camera(np.vstack([floor, wall])), -20)
    assert room.height_m == pytest.approx(2.0, abs=0.01)
    assert room.tilt_deg == pytest.approx(-22.0, abs=0.3)
    assert len(inl) >= 1900


def test_dtw_vektorisiert_wie_schleife():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(23, 3)), rng.normal(size=(31, 3))
    assert dtw_distance(a, b) == pytest.approx(dtw_distance_loops(a, b))
    assert dtw_distance(a, a) == 0.0


def test_shm_ohne_gemischte_bilder():
    from kinectsmarthome.hub.shm import DepthShm
    w = DepthShm("kinect_test_shm", shape=(120, 160), create=True)
    r = DepthShm("kinect_test_shm")
    stop, bad = threading.Event(), []

    def writer():
        k = 0
        while not stop.is_set():
            k += 1
            w.write(np.full((120, 160), k % 60000, np.uint16), float(k))

    th = threading.Thread(target=writer)
    th.start()
    for _ in range(3000):
        res = r.read()
        if res is not None and len(np.unique(res[2])) != 1:
            bad.append(res[0])
    stop.set()
    th.join()
    r.close()
    w.close()
    assert not bad


def test_profil_schluessel_und_platzhalter():
    p = Profile({"variables": {"raum": "iMultimedia"}, "actions": {
        "wischen:right": {"command": "{raum}_Sonos_Lautsprecher_Steuerung", "value": "NEXT"},
        "wischen:*": {"update": "iKinect_Letzte_Geste", "value": "{name}:{kind}"},
        "sprache:command=gute nacht": {"command": "iSzene_Gute_Nacht", "value": "ON"},
        "*:erkannt": {"update": "iKinect_Letzte_Geste", "value": "{name}"}}})
    ops = p.handle(Event("wischen", "right", 0.5))
    assert [str(o) for o in ops] == ["command iMultimedia_Sonos_Lautsprecher_Steuerung NEXT",
                                     "update iKinect_Letzte_Geste wischen:right"]
    assert p.handle(Event("sprache", "command", "gute nacht"))[0].item == "iSzene_Gute_Nacht"
    assert p.handle(Event("winken", "erkannt", 0.01))[0].value == "winken"
