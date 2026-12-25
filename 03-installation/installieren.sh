#!/usr/bin/env bash
# Systempakete, udev-Regel, Sperrliste und Audio-Firmware für die Kinect v1 (Kapitel 3).
# Aufruf: sudo bash 03-installation/installieren.sh
set -euo pipefail
HIER="$(cd "$(dirname "$0")" && pwd)"
BENUTZER="${SUDO_USER:-$USER}"

if [ "$(id -u)" -ne 0 ]; then
  echo "Bitte mit sudo aufrufen: sudo bash 03-installation/installieren.sh" >&2
  exit 1
fi

echo "== Pakete"
apt-get update
apt-get install -y git cmake build-essential pkg-config libusb-1.0-0-dev \
  python3-venv python3-dev cython3 libportaudio2 alsa-utils kinect-audio-setup || {
  echo "kinect-audio-setup nicht verfügbar – Ton später, alles andere geht trotzdem." >&2
  apt-get install -y git cmake build-essential pkg-config libusb-1.0-0-dev \
    python3-venv python3-dev cython3 libportaudio2 alsa-utils
}
apt-get install -y libfreenect-dev || echo "libfreenect-dev fehlt – freenect_bauen.sh baut sie mit."

echo "== udev-Regel"
install -m 644 "$HIER/51-kinect.rules" /etc/udev/rules.d/51-kinect.rules
udevadm control --reload-rules
udevadm trigger

echo "== Sperrliste gspca_kinect"
install -m 644 "$HIER/blacklist-kinect.conf" /etc/modprobe.d/blacklist-kinect.conf
modprobe -r gspca_kinect 2>/dev/null || true

echo "== Gruppe plugdev"
usermod -aG plugdev "$BENUTZER"

echo
echo "Fertig. Einmal ab- und wieder anmelden (neue Gruppe), Kinect neu einstecken,"
echo "dann: python3 03-installation/pruefen.py"
