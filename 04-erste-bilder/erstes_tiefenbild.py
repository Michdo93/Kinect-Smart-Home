"""Ein einziges Tiefenbild – nur mit libfreenect, ohne Begleitbibliothek (Kapitel 4)."""

import sys

import freenect
import numpy as np

result = freenect.sync_get_depth(0, freenect.DEPTH_MM)
if result is None:                      # keine Kinect, kein Netzteil oder keine Rechte
    sys.exit("Keine Kinect gefunden – 03-installation/pruefen.py hilft weiter.")
depth, timestamp = result
print("Form:", depth.shape, "Typ:", depth.dtype)
print("Mitte:", depth[240, 320], "mm")
valid = depth[depth > 0]
print(f"gültig: {100 * valid.size / depth.size:.1f} %, nächster Punkt {valid.min()} mm, "
      f"fernster {valid.max()} mm")
freenect.sync_stop()
