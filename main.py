import cv2
import time

from src.detection import PersonDetector
from src.visualization import draw_label, get_track_color
from src.metrics import PerformanceMonitor
from src.pose import draw_keypoints, draw_skeleton
from src.actions import classify_action, calculate_angle
from src.zones import Zone
from src.dwell import DwellTracker

def main():
    video_path = "data/CCTV_FOOTAGE.mp4"
    detector = PersonDetector()
    
    monitor = PerformanceMonitor()
    dwell_tracker = DwellTracker(
        missing_timeout=1.0
    )

    zones = [

        Zone(
            name="Zone A",
            points=[(846, 124), (965, 104), (1179, 468), (978, 511)],
            color=(0, 255, 0)
        ),

        Zone(
            name="Zone B",
            points=[(495, 122), (686, 109), (725, 550), (435, 541)],
            color=(255, 100, 0)
        ),
        Zone(
                    name="Zone C",
                    points=[(126, 186), (402, 142), (227, 548), (1, 521)],
                    color=(255, 100, 0)
                )
    ]
        
    cap = cv2.VideoCapture(video_path)

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        raise RuntimeError("Invalid source video FPS")

    frame_index = 0
    
    unique_ids = set()
    if not cap.isOpened():
        raise RuntimeError("Unable to open video") 
    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        cap.release()
        raise RuntimeError("Invalid source video FPS")

    frame_index = 0
    
    
    try:
        while True:
            
            start_time = time.perf_counter()
            success, frame = cap.read()
            if not success:
                break
            video_timestamp = frame_index / source_fps
            frame_index += 1    
            frame = cv2.resize(frame, (1280, 720))
            
            
            result = detector.track(frame)
            for zone in zones:
                zone.draw(frame)
            
            zone_counts = {
                zone.name:0
                for zone in zones
            }
            
            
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
                foot_point = (cx, y2)

                if track_id is not None:

                    zone_labels = []

                    for zone in zones:

                        inside = zone.contains(foot_point)

                        dwell_tracker.update(
                            track_id,
                            zone.name,
                            inside,
                            video_timestamp
                        )

                        if inside:

                            zone_counts[zone.name] += 1

                            dwell_time = dwell_tracker.get_dwell(
                                track_id,
                                zone.name,
                                video_timestamp
                            )

                            zone_labels.append(
                                f"{zone.name}: {dwell_time:.1f}s"
                            )

                    if zone_labels:

                        draw_label(
                            frame,
                            " | ".join(zone_labels),
                            (x1, y2 + 50),
                            background=(30, 30, 30),
                            text_color=(255, 255, 255)
                        )
                
                
            draw_label(frame, f"Tracked: {len(active_ids)}", (20, 140), background=(30, 30, 30))
            draw_label(frame, f"Unique IDs: {len(unique_ids)}", (20, 175), background=(30, 30, 30))

            elapsed = time.perf_counter() - start_time
            monitor.update(elapsed)
            dwell_tracker.handle_missing(
                active_ids,
                video_timestamp
            )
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
            for index, zone in enumerate(zones):

                draw_label(
                    frame,
                    f"{zone.name}: {zone_counts[zone.name]} people",
                    (20, 210 + index * 35),
                    background=(30, 30, 30),
                    text_color=zone.color
                )
            draw_label(
                frame,
                f"Video Time: {video_timestamp:.2f}s",
                (20, 280),
                background=(30, 30, 30)
            )
            cv2.imshow("VisionTrack AI", frame)
            if cv2.waitKey(1) & 0xff == ord("q"):
                break
            

    finally:    
        cap.release()
        cv2. destroyAllWindows()
        
        dwell_tracker.finalize()

        print("\n===== Zone Analytics =====")

        for key, duration in dwell_tracker.total_dwell.items():

            track_id, zone_name = key

            print(
                f"ID {track_id} | "
                f"{zone_name} | "
                f"Dwell: {duration:.2f}s"
            )
            
        print("\n===== Performance Summary =====")

        print("Total frames:", monitor.total_frames)

        print("Measured frames:", monitor.measured_frames)

        print(f"Average FPS: {monitor.average_fps:.2f}")

        print(f"Recent latency: {monitor.latency:.2f} ms")
    
if __name__ == "__main__":
    main()
