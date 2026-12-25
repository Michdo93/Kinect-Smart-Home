# Kinect-Smart-Home

Begleit-Repository zum Buch **„Smart Home & Kinect“** von Michael Christian Dörflinger
(Reihe *Smart Home & X*). Eine Kinect v1 (Xbox 360) am Raspberry Pi wird zum Sensor für
openHAB 5: unsichtbare Schalter im Raum, Gesten, Haltung, Finger, Klatschen, Richtung und
Sprachbefehle, Kniebeugen, ein Projektionstisch und ein Theremin – über MQTT (Ansatz A),
direkt über die REST-API (Ansatz B) oder beides (Hybrid).

Alle Beispiele laufen auch **ohne Kinect** im eingebauten Simulator (`--sim <szene>`),
der Tiefe, Farbe, Bewegungssensor, Skelett-Wahrheit und Ton der vier Mikrofone erzeugt.

## Voraussetzungen

- Raspberry Pi 4/5 (64 Bit) oder ein Linux-PC, Python 3.10 – 3.13
- Kinect v1 mit dem Adapter mit eigenem Netzteil (für die echte Hardware)
- openHAB 5 für die Kapitel 19 – 25, Mosquitto für Ansatz A
- Für die REST-Programme: [`python-openhab-rest-client`](https://pypi.org/project/python-openhab-rest-client/) ≥ 21.4.1

## Installation

```bash
git clone https://github.com/Michdo93/Kinect-Smart-Home.git
cd Kinect-Smart-Home
sudo bash 03-installation/installieren.sh        # Pakete, udev-Regel, Sperrliste, Audio-Firmware
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
bash 03-installation/freenect_bauen.sh            # Python-Bindings für libfreenect
bash 03-installation/modell_laden.sh lite         # MediaPipe-Pose-Modell (Kapitel 9)
python3 03-installation/pruefen.py                # ist alles bereit?
```

Ohne Kinect genügen `pip install -r requirements.txt` und `pip install -e .`; dann mit
`--sim` starten, z. B. `python3 04-erste-bilder/bilder_anzeigen.py --sim wohnzimmer`.

## Zugangsdaten

```bash
cp config/config.example.yaml config/config.yaml
chmod 600 config/config.yaml
```

MQTT-Passwort (`mqtt.passwort`) und openHAB-API-Token (`openhab.token`) gehören nur in
`config/config.yaml` – die Datei steht in `.gitignore`. Das Token kann auch aus der
Umgebungsvariable `OPENHAB_TOKEN` kommen. Die Konfigurationen unter `sim/config/`
enthalten keine Geheimnisse.

## Inhalt

| Kapitel | Ordner | Inhalt |
|---|---|---|
| 2 | `kinectsmarthome/sim/`, `sim/szenen/` | Simulator: Strahlverfolgung, Personen, Hände, Ton, Projektor |
| 3 | `03-installation/` | Installation, udev-Regel, freenect-Bindings, Modelle, `pruefen.py` |
| 4 | `04-erste-bilder/` | erstes Tiefenbild, Farbe + Tiefe, IR-Bild, Aufnahme |
| 5 | `05-abstaende/` | Entfernung messen, Rauschen |
| 6 | `06-punktwolke/` | Lochkamera, Punktwolke als PLY, Abstand zweier Punkte |
| 7 | `07-raumgeometrie/` | Neigung, Fußboden per RANSAC, `data/raum.yaml` |
| 8 | `08-vordergrund/` | Hintergrund, Vordergrund, Objekte vermessen |
| 9 | `09-skelett/` | Skelett aus MediaPipe und Tiefe, im Raum |
| 10 | `10-posen-gesten/` | Haltung, Gesten, eigene Gesten (DTW), Hände und Finger |
| 11 | `11-audio/` | Tongeräte, Pegel, Aufnahme, Klatschen und Klopfen |
| 12 | `12-audio-richtung/` | Kanäle prüfen, Richtung (GCC-/SRP-PHAT), Beamforming |
| 13 | `13-sprache/` | Sprachbefehle mit Vosk, Weckwort |
| 14 | `14-led-motor/` | LED-Signale, Motor, Person ins Bild holen |
| 15 | `15-hub/` | Kinect-Hub: ZeroMQ und Shared Memory |
| 16 | `16-clients/` | Clients: Tiefe empfangen, Shared Memory lesen, Befehle |
| 17 | `17-netzwerk/` | Bandbreite und Kodierungen |
| 18 | `kinectsmarthome/pipeline.py`, `service.py` | Architektur: Pipeline und Dienst |
| 19 | `19-mqtt/` | Ansatz A: Gateway, Mosquitto, openHAB-Things, Regeln (DSL/JS/Python) |
| 20 | `20-rest/` | Ansatz B: REST-Test, Profil prüfen, Fernbedienung |
| 21 | `21-hybrid/` | Hybrid: schnelle Aktionen direkt, der Rest über Regeln |
| 22 | `22-hotspots/` | unsichtbare Schalter |
| 23 | `23-gestensteuerung/` | Gestensteuerung und Trockenlauf |
| 24 | `24-projektion/` | Projektionstisch: Kalibrierung, Touch-Oberfläche |
| 25 | `25-bewegung/` | Kniebeugen zählen, Morgenroutine |
| 26 | `26-theremin/` | Theremin aus der Luft |
| 27 | `27-dauerbetrieb/` | systemd-Dienste, Rechenzeit messen |
| – | `00-virtuelle-geraete/` | virtuelle Items, Sitemap und ein Mini-openHAB |

## Tests

```bash
pip install pytest
python3 -m pytest -q tests
```

## Unterstützen

Wenn Ihnen Buch und Code helfen, freue ich mich über einen Kaffee:
[buymeacoffee.com/Michdo93](https://buymeacoffee.com/Michdo93)

## Lizenz

MIT – siehe [LICENSE](LICENSE).
