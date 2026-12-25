#!/usr/bin/env bash
# Mosquitto installieren und für eine Kinect einrichten (Kapitel 19).
#   sudo bash 19-mqtt/setup_mosquitto.sh wohnzimmer
# Jede Kinect bekommt einen eigenen Benutzer kinect-<name>. Die Passwörter werden
# interaktiv abgefragt – nichts landet in der Shell-Historie.
set -euo pipefail
NAME="${1:?Name der Kinect angeben, z. B. wohnzimmer}"
DIR="$(cd "$(dirname "$0")" && pwd)"

apt-get install -y mosquitto mosquitto-clients
install -m 644 "$DIR/mosquitto/kinect.conf" /etc/mosquitto/conf.d/kinect.conf

ACL=/etc/mosquitto/acl
if ! grep -q "^user kinect-$NAME\$" "$ACL" 2>/dev/null; then
  cat >> "$ACL" <<ACLEOF
user kinect-$NAME
topic write kinect/$NAME/status
topic write kinect/$NAME/event
topic write kinect/$NAME/json
topic write kinect/$NAME/state/#
topic read  kinect/$NAME/set/#

ACLEOF
fi
if ! grep -q "^user openhab\$" "$ACL"; then
  printf 'user openhab\ntopic read  kinect/#\ntopic write kinect/+/set/#\n' >> "$ACL"
fi
chown root:mosquitto "$ACL" && chmod 640 "$ACL"

touch /etc/mosquitto/passwd
for user in "kinect-$NAME" openhab; do
  if ! grep -q "^$user:" /etc/mosquitto/passwd; then
    echo "Passwort für MQTT-Benutzer '$user':"
    mosquitto_passwd /etc/mosquitto/passwd "$user"
  fi
done
chown root:mosquitto /etc/mosquitto/passwd && chmod 640 /etc/mosquitto/passwd

systemctl enable mosquitto
systemctl restart mosquitto
cat <<TXT

In config/config.yaml eintragen:
  mqtt: {host: localhost, benutzer: kinect-$NAME, passwort: <passwort>}
Test:
  mosquitto_sub -h localhost -u openhab -P <passwort> -t 'kinect/#' -v
TXT
