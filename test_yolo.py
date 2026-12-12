from ultralytics import YOLO
import cv2
import torch



def main():
    model = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture("data/CCTV_FOOTAGE.mp4")

    success, frame= cap.read()

    cap.release()

    if not success:
        raise RuntimeError("Unable to read frame")

    results = model.predict(
        source=frame,
        device=0 if torch.cuda.is_available() else "cpu",
        classes=[0],
        conf =0.35,
        verbose=False
    )

    for box in results[0].boxes:
        coordinates = box.xyxy[0].tolist()
    
        confidence = box.conf.item()
    
        class_id = int(box.cls.item())
    
        print("Bounding box:", coordinates)
        print("Confidence:", confidence)
        print("Class ID:", class_id)

    annotated_frame = results[0].plot()

    cv2.imshow("Yolo Detection", annotated_frame)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
