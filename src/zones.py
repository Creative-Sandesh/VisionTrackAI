import cv2
import numpy as np


class Zone:

    def __init__(self, name, points, color):

        if len(points) < 3:
            raise ValueError(
                "A zone requires at least three points"
            )

        self.name = name

        self.polygon = np.array(
            points,
            dtype=np.int32
        )

        self.color = color

    def contains(self, point):

        result = cv2.pointPolygonTest(
            self.polygon,
            (float(point[0]), float(point[1])),
            False
        )

        return result >= 0
    
    def draw(self, frame, alpha=0.15):

        overlay = frame.copy()

        cv2.fillPoly(
            overlay,
            [self.polygon],
            self.color
        )

        cv2.addWeighted(
            overlay,
            alpha,
            frame,
            1 - alpha,
            0,
            frame
        )

        cv2.polylines(
            frame,
            [self.polygon],
            True,
            self.color,
            2,
            cv2.LINE_AA
        )

        x, y = self.polygon[0]

        cv2.putText(
            frame,
            self.name,
            (int(x), max(20, int(y) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            self.color,
            2,
            cv2.LINE_AA
        )