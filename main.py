import cv2
import time

from src.detection import PersonDetector
from src.visualization import draw_label, get_track_color
from src.metrics import PerformanceMonitor
from src.pose import draw_keypoints, draw_skeleton
from src.actions import classify_action, calculate_angle

def main():
    video_path = "data/CCTV_FOOTAGE.mp4"
    detector = PersonDetector()
    
    monitor = PerformanceMonitor()
    
    cap = cv2.VideoCapture(video_path)

    
    unique_ids = set()
    if not cap.isOpened():
        raise RuntimeError("Unable to open video") 

    try:
        while True:
            
            start_time = time.perf_counter()
            success, frame = cap.read()
            if not success:
                break
            frame = cv2.resize(frame, (1280, 720))
            
            
            result = detector.track(frame)
            
            #transfering detection data once per frame
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            if result.boxes.id is not None:
                track_ids = (
                    result.boxes.id
                    .int()
                    .cpu()
                    .tolist()
                )

            else:
                track_ids = [None] * len(boxes)
            person_count = len(boxes)
            
            #ai inference
            
            poses = None
            if result.keypoints is not None:
                poses = result.keypoints.data.cpu().numpy()
            
            if poses is not None:
                for bbox, person in zip(boxes,poses):
                    x1,y1,x2,y2 = map(int, bbox)

                    draw_skeleton(frame, person)

                    draw_keypoints(frame, person)

                    action = classify_action(person)

                    draw_label(frame,action,(x1,y2 +25), background=(30,30,30), text_color=(0,255,255))

                    left_hip = person[11]
                    left_knee = person[13]
                    left_ankle = person[15]

                    if min(left_hip[2],left_knee[2],left_ankle[2]) >= 0.5:
                        angle = calculate_angle(
                            left_hip, left_knee,left_ankle
                        )
                        if angle is not None:
                            draw_label(frame,f"{angle:.1f} deg", (int(left_knee[0]),int(left_knee[1])), background=(30,30,30), text_color=(0,255,255),font_scale=0.5)
                            print("Left knee angle:", angle)
            


            active_ids = {track_id for track_id in track_ids if track_id is not None}
            unique_ids.update(active_ids)

            #draw detection information
            for bbox, confidence, track_id in zip(boxes, confidences, track_ids):
                
                color = get_track_color(track_id)
                x1,y1,x2,y2 = map(int,bbox)
                
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )
                if track_id is not None:

                    label = f"ID: {track_id} | Conf: {confidence:.2f}"

                else:

                    label = f"Untracked | Conf: {confidence:.2f}"
                
                
                draw_label(frame,label,(x1,y1-5),background=color,text_color=(0,0,0))
                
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
                
                
            draw_label(frame, f"Tracked: {len(active_ids)}", (20, 140), background=(30, 30, 30))
            draw_label(frame, f"Unique IDs: {len(unique_ids)}", (20, 175), background=(30, 30, 30))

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
