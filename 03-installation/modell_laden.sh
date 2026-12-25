#!/usr/bin/env bash
# MediaPipe-Modelle nach models/ laden (Kapitel 3, 9 und 10).
# Aufruf: bash 03-installation/modell_laden.sh [lite|full|heavy|haende]
set -euo pipefail
WAS="${1:-lite}"
ZIEL="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$ZIEL"
BASIS=https://storage.googleapis.com/mediapipe-models
case "$WAS" in
  lite|full|heavy)
    curl -fsSL -o "$ZIEL/pose_landmarker_${WAS}.task" \
      "$BASIS/pose_landmarker/pose_landmarker_${WAS}/float16/latest/pose_landmarker_${WAS}.task"
    echo "Gespeichert: $ZIEL/pose_landmarker_${WAS}.task" ;;
  haende)
    curl -fsSL -o "$ZIEL/hand_landmarker.task" \
      "$BASIS/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    echo "Gespeichert: $ZIEL/hand_landmarker.task" ;;
  *) echo "lite, full, heavy oder haende" >&2; exit 1 ;;
esac
