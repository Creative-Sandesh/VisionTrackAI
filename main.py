import cv2
import time
from src.detection import PersonDetector
from src.visualization import draw_label
from src.metrics import PerformanceMonitor

def main():
    video_path = "data/CCTV_FOOTAGE.mp4"
    detector = PersonDetector()
    
    monitor = PerformanceMonitor()
    
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video") 

    try:
        while True:
            
            start_time = time.perf_counter()
            success, frame = cap.read()
            if not success:
                break
            frame = cv2.resize(frame, (1280, 720))
            #ai inference
            result = detector.detect(frame)
            
            
            #transfering detection data once per frame
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            person_count = len(boxes)

            #draw detection information
            for bbox, confidence in zip(boxes, confidences):
                
                x1,y1,x2,y2 = map(int,bbox)
                
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )
                label = f"Person | Conf: {confidence}"
                draw_label(frame,label,(x1,y1-5))
                
                # Center point
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                cv2.circle(
                    frame,
                    (cx, cy),
                    4,
                    (255, 0, 0),
                    -1
                )
                # Foot point
                cv2.circle(
                    frame,
                    (cx, y2),
                    4,
                    (0, 0, 255),
                    -1
                )
                
                
            elapsed = time.perf_counter() - start_time
            monitor.update(elapsed)

            # Information overlay runs once for every frame, including empty frames.
            draw_label(
                frame,
                f"FPS: {monitor.fps:.1f}",
                (20, 35),
                background=(30, 30, 30),
                text_color=(0, 255, 255),
                font_scale=0.8
            )
            draw_label(
                frame,
                f"People: {person_count}",
                (20, 70),
                background=(30, 30, 30),
                font_scale=0.8
            )
            draw_label(
                frame,
                f"Latency: {monitor.latency:.1f} ms",
                (20, 105),
                background=(30, 30, 30),
                font_scale=0.8
            )
            
            cv2.imshow("Vision Track", frame)
            if cv2.waitKey(1) & 0xff == ord("q"):
                break
            

    finally:    
        cap.release()
        cv2. destroyAllWindows()
        print("\n===== Performance Summary =====")

        print("Total frames:", monitor.total_frames)

        print("Measured frames:", monitor.measured_frames)

        print(f"Average FPS: {monitor.average_fps:.2f}")

        print(f"Recent latency: {monitor.latency:.2f} ms")
    
if __name__ == "__main__":
    main()
