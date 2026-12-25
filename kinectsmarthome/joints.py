"""Die 20 Gelenke des Kinect-for-Windows-SDK 1.8 – Namen und Reihenfolge (Kapitel 9)."""

from enum import IntEnum


class J(IntEnum):
    HIP_CENTER = 0
    SPINE = 1
    SHOULDER_CENTER = 2
    HEAD = 3
    SHOULDER_LEFT = 4
    ELBOW_LEFT = 5
    WRIST_LEFT = 6
    HAND_LEFT = 7
    SHOULDER_RIGHT = 8
    ELBOW_RIGHT = 9
    WRIST_RIGHT = 10
    HAND_RIGHT = 11
    HIP_LEFT = 12
    KNEE_LEFT = 13
    ANKLE_LEFT = 14
    FOOT_LEFT = 15
    HIP_RIGHT = 16
    KNEE_RIGHT = 17
    ANKLE_RIGHT = 18
    FOOT_RIGHT = 19


NAMES = [j.name.lower() for j in J]
N_JOINTS = len(J)

BONES = [
    (J.HIP_CENTER, J.SPINE), (J.SPINE, J.SHOULDER_CENTER), (J.SHOULDER_CENTER, J.HEAD),
    (J.SHOULDER_CENTER, J.SHOULDER_LEFT), (J.SHOULDER_LEFT, J.ELBOW_LEFT),
    (J.ELBOW_LEFT, J.WRIST_LEFT), (J.WRIST_LEFT, J.HAND_LEFT),
    (J.SHOULDER_CENTER, J.SHOULDER_RIGHT), (J.SHOULDER_RIGHT, J.ELBOW_RIGHT),
    (J.ELBOW_RIGHT, J.WRIST_RIGHT), (J.WRIST_RIGHT, J.HAND_RIGHT),
    (J.HIP_CENTER, J.HIP_LEFT), (J.HIP_LEFT, J.KNEE_LEFT), (J.KNEE_LEFT, J.ANKLE_LEFT),
    (J.ANKLE_LEFT, J.FOOT_LEFT), (J.HIP_CENTER, J.HIP_RIGHT), (J.HIP_RIGHT, J.KNEE_RIGHT),
    (J.KNEE_RIGHT, J.ANKLE_RIGHT), (J.ANKLE_RIGHT, J.FOOT_RIGHT),
]

# MediaPipe Pose (33 Punkte) -> Kinect-Gelenke. Listen werden gemittelt.
MP = {
    J.HEAD: [7, 8],                      # Ohren
    J.SHOULDER_CENTER: [11, 12],
    J.HIP_CENTER: [23, 24],
    J.SHOULDER_LEFT: [11], J.SHOULDER_RIGHT: [12],
    J.ELBOW_LEFT: [13], J.ELBOW_RIGHT: [14],
    J.WRIST_LEFT: [15], J.WRIST_RIGHT: [16],
    J.HAND_LEFT: [19, 17], J.HAND_RIGHT: [20, 18],     # Zeige- und kleiner Finger
    J.HIP_LEFT: [23], J.HIP_RIGHT: [24],
    J.KNEE_LEFT: [25], J.KNEE_RIGHT: [26],
    J.ANKLE_LEFT: [27], J.ANKLE_RIGHT: [28],
    J.FOOT_LEFT: [31], J.FOOT_RIGHT: [32],             # Fußspitzen
}
SPINE_FRACTION = 0.45                    # SPINE: 45 % von der Hüft- zur Schultermitte


def from_mediapipe(points):
    """(33, k) MediaPipe-Punkte -> (20, k) Kinect-Gelenke."""
    import numpy as np
    pts = np.asarray(points, dtype=float)
    out = np.zeros((N_JOINTS, pts.shape[1]))
    for j, idx in MP.items():
        out[j] = pts[idx].mean(axis=0)
    out[J.SPINE] = out[J.HIP_CENTER] + SPINE_FRACTION * (out[J.SHOULDER_CENTER] -
                                                         out[J.HIP_CENTER])
    return out
