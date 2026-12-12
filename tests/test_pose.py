import cv2
import torch
from ultralytics import YOLO



def main():
    model = YOLO("yolo11n-pose.pt")

    cap = cv2.VideoCapture("data/CCTV_FOOTAGE.mp4")

    success, frame = cap.read()

    cap.release()

    if not success:
        raise RuntimeError("Unable to read video")
    frame1 = cv2.resize(frame,(1280,720))
    results = model.predict(
        source=frame1,
        device=0 if torch.cuda.is_available() else "cpu",
        conf=0.35,
        imgsz=960,
        quantize=16 if torch.cuda.is_available() else 32,
        verbose=False
    )

    result = results[0]

    print("Detected people:", len(result.boxes))

    if result.keypoints is not None:
        print("Keypoint shape:", result.keypoints.data.shape)

    if result.keypoints is not None:

        poses = result.keypoints.data.cpu().numpy()

        for person_index, person in enumerate(poses):

            print(f"\nPerson {person_index + 1}")

            for joint_index, joint in enumerate(person):

                x, y, confidence = joint

                print(
                    f"Joint {joint_index}: "
                    f"X={x:.1f}, "
                    f"Y={y:.1f}, "
                    f"Conf={confidence:.2f}"
                )
    annotated_frame = result.plot()

    cv2.imshow("VisionTrack AI - Pose Test", annotated_frame)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
