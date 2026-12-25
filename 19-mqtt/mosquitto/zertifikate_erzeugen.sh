#!/usr/bin/env bash
# Eigene kleine CA und ein Server-Zertifikat für Mosquitto (Kapitel 19).
# Aufruf: sudo bash 19-mqtt/mosquitto/zertifikate_erzeugen.sh kinect.local
set -euo pipefail
HOST="${1:-$(hostname -f)}"
ZIEL=/etc/mosquitto/certs
mkdir -p "$ZIEL"
cd "$ZIEL"
openssl req -new -x509 -days 3650 -nodes -subj "/CN=Kinect-CA" -keyout ca.key -out ca.crt
openssl req -new -nodes -subj "/CN=$HOST" -keyout server.key -out server.csr
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 825 \
  -extfile <(printf "subjectAltName=DNS:%s" "$HOST") -out server.crt
chown root:mosquitto server.key && chmod 640 server.key
rm server.csr
echo "Fertig. ca.crt auf die Clients kopieren (openHAB, Gateway), dann mqtt.tls: true."
