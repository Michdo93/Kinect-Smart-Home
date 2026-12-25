# ============================================================================
# Kapitel 19 – Ansatz A mit Python Scripting (openHAB 5)
# Datei: $OPENHAB_CONF/automation/python/kinect_mqtt.py
# Nur EINE Sprachvariante (DSL, JS oder Python) gleichzeitig aktivieren!
# ============================================================================

import json

from openhab import rule, Registry
from openhab.triggers import when

import scope

KANAL = "mqtt:topic:mosquitto:kinect_wohnzimmer"
RAUM = "iMultimedia"
LICHT = f"{RAUM}_Hue_Lampen_Schalter"
MUSIK = f"{RAUM}_Sonos_Lautsprecher_Steuerung"
LAUT = f"{RAUM}_Sonos_Lautsprecher_Lautstaerke"


def _befehl(name, wert):
    Registry.getItem(name).sendCommand(wert)


def _signal(name):
    _befehl("Kinect_Wohnzimmer_Signal", name)


def _umschalten(name):
    _befehl(name, scope.OFF if Registry.getItemState(name) == scope.ON else scope.ON)


AKTIONEN = {
    "tuer_schalter:enter": lambda: (_umschalten(LICHT), _signal("ok")),
    "klatschen:double": lambda: (_umschalten(LICHT), _signal("ok")),
    "sofa_ecke:hold": lambda: _befehl("iSzene_Kinoabend", "ON"),
    "wischen:right": lambda: _befehl(MUSIK, "NEXT"),
    "wischen:left": lambda: _befehl(MUSIK, "PREVIOUS"),
    "kreis:cw": lambda: _befehl(LAUT, "INCREASE"),
    "kreis:ccw": lambda: _befehl(LAUT, "DECREASE"),
    "druecken:push": lambda: _befehl(MUSIK, "PAUSE"),
    "sprache:command=licht an": lambda: _befehl(LICHT, "ON"),
    "sprache:command=licht aus": lambda: _befehl(LICHT, "OFF"),
    "sprache:command=fernseher aus": lambda: _befehl("iMultimedia_Samsung_TV_Power", "OFF"),
    "sprache:command=gute nacht": lambda: _befehl("iSzene_Gute_Nacht", "ON"),
}


@rule()
@when(f"Channel {KANAL}:event triggered")
def kinect_ereignis(module, input):
    aktion = AKTIONEN.get(str(input["event"].getEvent()))
    if aktion:
        aktion()


@rule()
@when(f"Channel {KANAL}:json triggered")
def kinect_dimmen(module, input):
    e = json.loads(str(input["event"].getEvent()))
    if e.get("name") != "dimmen":
        return
    if e.get("kind") in ("level", "end"):
        _befehl("iMultimedia_Hue_Lampen_Helligkeit", str(e["value"]))
    if e.get("kind") == "start":
        _signal("active")
    if e.get("kind") == "end":
        _signal("idle")


@rule()
@when("Item iSmartHome_Alarm changed")
def kinect_alarm(module, input):
    _signal("alarm" if Registry.getItemState("iSmartHome_Alarm") == scope.ON else "idle")


@rule()
@when("Item iKinect_Pause changed")
def kinect_pause(module, input):
    _befehl("Kinect_Wohnzimmer_Pause", "ON" if Registry.getItemState("iKinect_Pause") == scope.ON else "OFF")
