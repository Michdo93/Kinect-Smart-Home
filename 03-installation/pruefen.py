"""Ist alles bereit? Pakete, Kinect am USB, System, libfreenect, Ton, Modelle (Kapitel 3)."""

import grp
import importlib
import os
import pwd
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
open_points = 0


def line(status, text, hint=""):
    global open_points
    print(f"  {status:<5} {text}")
    if hint:
        print(f"          -> {hint}")
    if status == "FEHLT":
        open_points += 1


def package(mod, hint, optional=False):
    try:
        m = importlib.import_module(mod)
        version = getattr(m, "__version__", "")
        line("ok", f"{mod:<12} {version}".rstrip())
    except Exception as exc:                       # noqa: BLE001 – ImportError, OSError …
        line("Hinw." if optional else "FEHLT", f"{mod:<12} ({type(exc).__name__})", hint)


print("Python-Pakete")
package("numpy", "pip install -r requirements.txt")
package("cv2", "pip install -r requirements.txt")
package("yaml", "pip install -r requirements.txt")
package("zmq", "pip install -r requirements.txt")
package("paho.mqtt", "pip install -r requirements.txt")
package("freenect", "bash 03-installation/freenect_bauen.sh")
package("mediapipe", "pip install mediapipe", optional=True)
package("sounddevice", "pip install sounddevice; sudo apt install libportaudio2", optional=True)

print("\nKinect am USB")
try:
    lsusb = subprocess.run(["lsusb"], capture_output=True, text=True, timeout=5).stdout
except (OSError, subprocess.TimeoutExpired):
    lsusb = ""
parts = {"02b0": "Motor/LED", "02ae": "Kamera", "02ad": "Audio",
         "02bf": "Kamera (1473)", "02be": "Audio (1473)", "02c3": "Audio (Windows)"}
found = [name for pid, name in parts.items() if f"045e:{pid}" in lsusb]
if found:
    for name in found:
        line("ok", name)
else:
    line("FEHLT", "keine Kinect",
         "Netzteil eingesteckt? Der Kinect-Stecker braucht den Adapter mit eigenem Netzteil.")

print("\nSystem")
if Path("/etc/udev/rules.d/51-kinect.rules").exists():
    line("ok", "udev-Regel 51-kinect.rules")
else:
    line("FEHLT", "udev-Regel 51-kinect.rules", "sudo bash 03-installation/installieren.sh")
modules = Path("/proc/modules").read_text() if Path("/proc/modules").exists() else ""
if "gspca_kinect" in modules:
    line("FEHLT", "Kernelmodul gspca_kinect geladen", "sudo modprobe -r gspca_kinect")
else:
    line("ok", "Kernelmodul gspca_kinect nicht geladen")
user = pwd.getpwuid(os.getuid()).pw_name
try:
    in_group = grp.getgrnam("plugdev").gr_gid in os.getgroups()
except KeyError:
    in_group = False
if in_group or os.getuid() == 0:
    line("ok", f"Benutzer {user} in Gruppe plugdev")
else:
    line("FEHLT", "Benutzer in Gruppe plugdev", "sudo usermod -aG plugdev $USER; neu anmelden")

print("\nlibfreenect")
try:
    import freenect
    ctx = freenect.init()
    n = freenect.num_devices(ctx) if ctx else 0
    if n:
        line("ok", f"{n} Kinect(s) für libfreenect sichtbar")
    else:
        line("FEHLT", "0 Kinect(s) für libfreenect sichtbar",
             "udev-Regel, Gruppe plugdev, gspca_kinect – siehe oben")
except Exception as exc:                           # noqa: BLE001
    line("FEHLT", f"libfreenect nicht nutzbar ({type(exc).__name__})",
         "bash 03-installation/freenect_bauen.sh")

print("\nTon")
try:
    cards = Path("/proc/asound/cards").read_text()
except OSError:
    cards = ""
if "kinect" in cards.lower():
    line("ok", "Kinect-Mikrofon als Aufnahmegerät")
else:
    line("Hinw.", "kein Kinect-Mikrofon",
         "sudo apt install kinect-audio-setup; Kinect neu einstecken (erst für Kapitel 11)")

print("\nModelle und Konfiguration")
pose = sorted((ROOT / "models").glob("pose_landmarker_*.task"))
line("ok" if pose else "Hinw.", pose[0].name if pose else "kein Pose-Modell",
     "" if pose else "bash 03-installation/modell_laden.sh lite")
cfg = ROOT / "config" / "config.yaml"
if cfg.exists():
    mode = cfg.stat().st_mode & 0o777
    line("ok" if mode & 0o077 == 0 else "Hinw.", f"config/config.yaml (Rechte {mode:o})",
         "" if mode & 0o077 == 0 else "chmod 600 config/config.yaml")
else:
    line("Hinw.", "config/config.yaml fehlt",
         "cp config/config.example.yaml config/config.yaml; chmod 600 config/config.yaml")

print()
print("Alles bereit." if open_points == 0 else f"{open_points} Punkt(e) offen.")
sys.exit(1 if open_points else 0)
