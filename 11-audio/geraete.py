"""Welche Tongeräte gibt es – und welches ist das Kinect-Mikrofon? (Kapitel 11)"""

import sys

try:
    import sounddevice as sd
except OSError as exc:                     # Paket da, aber PortAudio fehlt
    sys.exit(f"PortAudio fehlt ({exc}) – sudo apt install libportaudio2")
except ImportError:
    sys.exit("sounddevice fehlt – pip install sounddevice")

kinect = None
for i, d in enumerate(sd.query_devices()):
    if d["max_input_channels"] == 0:
        continue
    mark = ""
    if "kinect" in d["name"].lower() and d["max_input_channels"] >= 4:
        kinect, mark = i, "   <- Kinect"
    print(f"{i:3d}  {d['name']:<40} {d['max_input_channels']} Kanäle  "
          f"{d['default_samplerate']:.0f} Hz{mark}")
if kinect is None:
    print("Kein Kinect-Mikrofon gefunden – kinect-audio-setup installiert, Kinect neu eingesteckt?")
