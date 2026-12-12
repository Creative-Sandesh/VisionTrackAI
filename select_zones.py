import cv2
import numpy as np

points = []


def mouse_callback(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        points.append((x, y))

        print(f"Point selected: ({x}, {y})")


cap = cv2.VideoCapture("data/CCTV_FOOTAGE.mp4")

success, frame = cap.read()

cap.release()

if not success:
    raise RuntimeError("Unable to read video")

frame = cv2.resize(frame, (1280, 720))

window_name = "VisionTrack AI - Zone Selector"

cv2.namedWindow(window_name)

cv2.setMouseCallback(
    window_name,
    mouse_callback
)

while True:

    display = frame.copy()

    for point in points:

        cv2.circle(
            display,
            point,
            5,
            (0, 255, 0),
            -1
        )

    if len(points) >= 2:

        polygon = np.array(
            points,
            dtype=np.int32
        )

        cv2.polylines(
            display,
            [polygon],
            len(points) >= 3,
            (0, 255, 0),
            2
        )

    cv2.imshow(window_name, display)

    key = cv2.waitKey(20) & 0xFF

    if key == ord("r"):
        points.clear()

    elif key == ord("u"):

        if points:
            points.pop()

    elif key == ord("s"):

        if len(points) >= 3:
            print("Polygon:", points)

    elif key == ord("q"):
        break

cv2.destroyAllWindows()