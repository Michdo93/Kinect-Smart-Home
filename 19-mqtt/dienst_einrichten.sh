#!/usr/bin/env bash
# Gateway, Fernbedienung oder Hub als systemd-Dienst einrichten (Kapitel 19, 20, 27).
#   sudo bash 19-mqtt/dienst_einrichten.sh gateway|fernbedienung|hub
# Legt den Benutzer "kinect" an, kopiert das Repo nach /opt/Kinect-Smart-Home, baut die
# venv samt freenect-Bindings, übernimmt config.yaml mit Rechten 600 und startet den Dienst.
set -euo pipefail
ART="${1:?gateway, fernbedienung oder hub}"
case "$ART" in gateway|fernbedienung|hub) ;; *) echo "gateway, fernbedienung oder hub" >&2; exit 1;; esac
QUELLE="$(cd "$(dirname "$0")/.." && pwd)"
ZIEL=/opt/Kinect-Smart-Home

id kinect >/dev/null 2>&1 || useradd --system --create-home --groups plugdev,audio,video kinect
rsync -a --delete --exclude .venv --exclude data --exclude output --exclude models \
      --exclude config/config.yaml "$QUELLE/" "$ZIEL/"
mkdir -p "$ZIEL/data" "$ZIEL/output" "$ZIEL/models"
[ -d "$QUELLE/models" ] && rsync -a "$QUELLE/models/" "$ZIEL/models/"
[ -f "$QUELLE/data/raum.yaml" ] && cp "$QUELLE"/data/*.yaml "$ZIEL/data/" 2>/dev/null || true
install -m 600 -o kinect -g kinect "$QUELLE/config/config.yaml" "$ZIEL/config/config.yaml"
chown -R kinect:kinect "$ZIEL"

if [ ! -x "$ZIEL/.venv/bin/python3" ]; then
  sudo -u kinect python3 -m venv "$ZIEL/.venv"
  sudo -u kinect "$ZIEL/.venv/bin/pip" install -r "$ZIEL/requirements.txt"
  sudo -u kinect "$ZIEL/.venv/bin/pip" install -e "$ZIEL"
  sudo -u kinect bash -c "source $ZIEL/.venv/bin/activate && bash $ZIEL/03-installation/freenect_bauen.sh"
fi

install -m 644 "$ZIEL/27-dauerbetrieb/kinect-$ART.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now "kinect-$ART"
systemctl --no-pager status "kinect-$ART" | head -5
echo "Protokoll: journalctl -u kinect-$ART -f"
