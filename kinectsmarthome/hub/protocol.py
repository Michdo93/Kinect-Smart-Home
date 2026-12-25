"""Selbstbeschreibende Nachrichten: Thema, JSON-Kopf, Nutzdaten (Kapitel 15)."""

from __future__ import annotations

import json
import zlib
from typing import Any, Dict, Tuple

import cv2
import numpy as np

TOPICS = ("depth", "video", "audio", "motion")


def encode_array(topic, arr, seq, t, codec="raw", extra=None):
    head = {"seq": seq, "t": t, "shape": list(arr.shape), "dtype": arr.dtype.str, "codec": codec}
    if extra:
        head.update(extra)                       # z. B. {"rate": 16000} beim Ton
    if codec == "raw":
        payload = np.ascontiguousarray(arr).tobytes()
    elif codec == "png":                         # verlustfrei, auch 16 Bit (Tiefe)
        ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        payload = buf.tobytes()
    elif codec == "jpeg":                        # verlustbehaftet, nur 8 Bit (Farbe)
        if arr.dtype != np.uint8:
            raise ValueError("JPEG nur für 8-Bit-Bilder (Farbe, IR) – Tiefe: raw, zlib oder png")
        img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        payload = buf.tobytes()
    elif codec == "zlib":
        payload = zlib.compress(np.ascontiguousarray(arr).tobytes(), 1)
    else:
        raise ValueError(f"unbekannte Kodierung {codec!r}")
    return [topic.encode(), json.dumps(head).encode(), payload]


def decode_array(parts) -> Tuple[str, Dict[str, Any], np.ndarray]:
    topic, head, payload = parts[0].decode(), json.loads(parts[1]), parts[2]
    codec, dtype, shape = head["codec"], np.dtype(head["dtype"]), tuple(head["shape"])
    if codec == "raw":
        arr = np.frombuffer(payload, dtype=dtype).reshape(shape)
    elif codec == "zlib":
        arr = np.frombuffer(zlib.decompress(payload), dtype=dtype).reshape(shape)
    elif codec == "png":
        arr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    elif codec == "jpeg":
        flag = cv2.IMREAD_COLOR if len(shape) == 3 else cv2.IMREAD_GRAYSCALE
        arr = cv2.imdecode(np.frombuffer(payload, np.uint8), flag)
        if len(shape) == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"unbekannte Kodierung {codec!r}")
    return topic, head, arr


def encode_json(topic, obj):
    return [topic.encode(), json.dumps(obj).encode(), b""]


def decode_json(parts):
    return parts[0].decode(), json.loads(parts[1])
