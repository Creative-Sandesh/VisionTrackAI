
COCO_SKELETON = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),

    (5, 6),

    (5, 7),
    (7, 9),

    (6, 8),
    (8, 10),

    (5, 11),
    (6, 12),

    (11, 12),

    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16)
]

import cv2
import numpy as np


def draw_keypoints(
    frame: np.ndarray,
    keypoints: np.ndarray,
    threshold: float = 0.5
):

    for x, y, confidence in keypoints:

        if confidence >= threshold:

            cv2.circle(
                frame,
                (int(x), int(y)),
                4,
                (0, 165, 255),
                -1,
                cv2.LINE_AA
            )
def draw_skeleton(frame:np.ndarray, keypoints: np.ndarray, threshold: float =0.5):
    for start, end in COCO_SKELETON:
        x1,y1,conf1 = keypoints[start]
        x2, y2, conf2 = keypoints[end]

        if conf1 >= threshold and conf2 >= threshold:
            cv2.line(frame,
                     (int(x1), int(y1)),
                     (int(x2), int(y2)),
                     
                     (255,255,0),
                     2,
                     cv2.LINE_AA)
