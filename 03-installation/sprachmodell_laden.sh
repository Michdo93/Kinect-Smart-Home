#!/usr/bin/env bash
# Kleines deutsches Vosk-Modell (rund 45 MB) nach models/ laden (Kapitel 13).
set -euo pipefail
ZIEL="$(cd "$(dirname "$0")/.." && pwd)/models"
NAME="vosk-model-small-de-0.15"
mkdir -p "$ZIEL"
cd "$ZIEL"
curl -fsSL -o "$NAME.zip" "https://alphacephei.com/vosk/models/$NAME.zip"
unzip -q -o "$NAME.zip"
rm "$NAME.zip"
echo "Gespeichert: $ZIEL/$NAME"
