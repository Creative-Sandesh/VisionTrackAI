
import cv2
import time
import math

from src.detection import PersonDetector
from src.visualization import draw_label, get_track_color
from src.metrics import PerformanceMonitor
from src.pose import draw_keypoints, draw_skeleton
from src.actions import calculate_angle
from src.zones import Zone
from src.dwell import DwellTracker
from src.behavior import BehaviorAnalyzer
from src.trajectory import TrajectoryTracker


def main():

    # Application configuration
    video_path = "data/CCTV_FOOTAGE.mp4"

    FRAME_SIZE = (1280, 720)
    LOITERING_THRESHOLD = 15.0

    SHOW_KNEE_ANGLE = False
    SHOW_TRAJECTORY = True
    SHOW_MOVEMENT_INFO = False

    # Initialize application modules
    detector = PersonDetector()
    monitor = PerformanceMonitor()

    behavior_analyzer = BehaviorAnalyzer(
        smoothing_seconds=0.5,
        walking_threshold=0.15
    )

    trajectory_tracker = TrajectoryTracker(
        max_points=90,
        min_distance=3.0,
        max_gap=1.0
    )

    dwell_tracker = DwellTracker(
        missing_timeout=1.0
    )

    # Define virtual zones
    zones = [
        Zone(
            name="Zone A",
            points=[
                (846, 124),
                (965, 104),
                (1179, 468),
                (978, 511)
            ],
            color=(0, 255, 0)
        ),

        Zone(
            name="Zone B",
            points=[
                (495, 122),
                (686, 109),
                (725, 550),
                (435, 541)
            ],
            color=(255, 100, 0)
        ),

        Zone(
            name="Zone C",
            points=[
                (126, 186),
                (402, 142),
                (227, 548),
                (1, 521)
            ],
            color=(255, 100, 50)
        )
    ]

    # Initialize video capture
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Unable to open video")

    # Validate source FPS
    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if not math.isfinite(source_fps) or source_fps <= 0:
        cap.release()
        raise RuntimeError("Invalid source video FPS")

    frame_index = 0
    unique_ids = set()

    print(f"Source FPS: {source_fps:.2f}")
    print("VisionTrack AI started")

    try:

        while True:

            start_time = time.perf_counter()

            # Read video frame
            success, frame = cap.read()

            if not success:
                break

            # Calculate video timestamp
            video_timestamp = frame_index / source_fps
            frame_index += 1

            frame = cv2.resize(frame, FRAME_SIZE)

            # Run detection, pose estimation and tracking
            result = detector.track(frame)

            # Transfer detection data to CPU
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()

            # Extract tracking IDs
            if result.boxes.id is not None:
                track_ids = (
                    result.boxes.id.int().cpu().tolist()
                )
            else:
                track_ids = [None] * len(boxes)

            person_count = len(boxes)

            # Extract pose keypoints
            poses = None

            if result.keypoints is not None:
                poses = result.keypoints.data.cpu().numpy()

            # Update tracking statistics
            active_ids = {
                track_id
                for track_id in track_ids
                if track_id is not None
            }

            unique_ids.update(active_ids)

            # Clean up inactive tracks
            dwell_tracker.handle_missing(
                active_ids,
                video_timestamp
            )

            behavior_analyzer.cleanup(video_timestamp)

            trajectory_tracker.cleanup(
                video_timestamp,
                timeout=5.0
            )

            # Initialize zone occupancy
            zone_counts = {
                zone.name: 0
                for zone in zones
            }

            # Draw virtual zones
            for zone in zones:
                zone.draw(frame)

            # Process each detected person
            for index, (
                bbox,
                confidence,
                track_id
            ) in enumerate(
                zip(boxes, confidences, track_ids)
            ):

                x1, y1, x2, y2 = map(int, bbox)

                color = get_track_color(track_id)

                # Calculate reference points
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                center = (cx, cy)
                foot_point = (cx, y2)

                # Retrieve corresponding pose
                person = None

                if poses is not None and index < len(poses):
                    person = poses[index]

                # Initialize behavior information
                action = "Unknown"
                direction = "Unknown"
                distance = 0.0

                if track_id is not None:

                    # Update movement trajectory
                    trajectory_tracker.update(
                        track_id,
                        center,
                        video_timestamp
                    )

                    # Draw movement trail
                    if SHOW_TRAJECTORY:
                        trajectory_tracker.draw(
                            frame,
                            track_id,
                            color
                        )

                    # Recognize human behavior
                    action = behavior_analyzer.update(
                        track_id=track_id,
                        bbox=bbox,
                        keypoints=person,
                        timestamp=video_timestamp
                    )

                    # Calculate optional movement information
                    if SHOW_MOVEMENT_INFO:

                        movement = (
                            behavior_analyzer.motion.classify(
                                track_id
                            )
                        )

                        if movement == "Walking":
                            direction = (
                                trajectory_tracker.get_direction(
                                    track_id
                                )
                            )
                        else:
                            direction = movement

                        distance = (
                            trajectory_tracker.get_distance(
                                track_id
                            )
                        )

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Prepare tracking label
                if track_id is not None:
                    label = (
                        f"ID: {track_id} | "
                        f"Conf: {confidence:.2f}"
                    )
                else:
                    label = (
                        f"Untracked | "
                        f"Conf: {confidence:.2f}"
                    )

                draw_label(
                    frame,
                    label,
                    (x1, y1 - 5),
                    background=color,
                    text_color=(0, 0, 0)
                )

                # Draw human pose
                if person is not None:

                    draw_skeleton(frame, person)
                    draw_keypoints(frame, person)

                    # Optional knee angle visualization
                    if SHOW_KNEE_ANGLE:

                        left_hip = person[11]
                        left_knee = person[13]
                        left_ankle = person[15]

                        if min(
                            left_hip[2],
                            left_knee[2],
                            left_ankle[2]
                        ) >= 0.5:

                            angle = calculate_angle(
                                left_hip,
                                left_knee,
                                left_ankle
                            )

                            if angle is not None:

                                draw_label(
                                    frame,
                                    f"{angle:.1f} deg",
                                    (
                                        int(left_knee[0]),
                                        int(left_knee[1])
                                    ),
                                    background=(30, 30, 30),
                                    text_color=(0, 255, 255),
                                    font_scale=0.5
                                )

                # Draw center point
                cv2.circle(
                    frame,
                    center,
                    4,
                    (255, 0, 0),
                    -1
                )

                # Draw foot point
                cv2.circle(
                    frame,
                    foot_point,
                    4,
                    (0, 0, 255),
                    -1
                )

                # Display recognized behavior
                draw_label(
                    frame,
                    f"Action: {action}",
                    (x1, y2 + 25),
                    background=(30, 30, 30),
                    text_color=(0, 255, 255)
                )

                # Initialize zone information
                zone_labels = []
                extended_dwell = False

                # Update zone membership and dwell time
                if track_id is not None:

                    for zone in zones:

                        inside = zone.contains(foot_point)

                        dwell_tracker.update(
                            track_id,
                            zone.name,
                            inside,
                            video_timestamp
                        )

                        if not inside:
                            continue

                        zone_counts[zone.name] += 1

                        # Calculate cumulative dwell
                        dwell_time = dwell_tracker.get_dwell(
                            track_id,
                            zone.name,
                            video_timestamp
                        )

                        # Calculate continuous dwell
                        current_dwell = (
                            dwell_tracker.get_current_dwell(
                                track_id,
                                zone.name,
                                video_timestamp
                            )
                        )

                        zone_labels.append(
                            f"{zone.name}: {dwell_time:.1f}s"
                        )

                        # Detect extended dwell
                        if current_dwell >= LOITERING_THRESHOLD:

                            extended_dwell = True

                            zone_labels.append(
                                f"Extended: {current_dwell:.1f}s"
                            )

                # Display zone analytics
                if zone_labels:

                    draw_label(
                        frame,
                        " | ".join(zone_labels),
                        (x1, y2 + 50),
                        background=(
                            (0, 100, 180)
                            if extended_dwell
                            else (30, 30, 30)
                        ),
                        text_color=(255, 255, 255)
                    )

                # Display movement direction and distance
                if SHOW_MOVEMENT_INFO and track_id is not None:

                    draw_label(
                        frame,
                        f"{direction} | {distance:.0f}px",
                        (x1, y2 + 75),
                        background=(30, 30, 30),
                        text_color=(255, 255, 255),
                        font_scale=0.5
                    )

            # Display tracking statistics
            draw_label(
                frame,
                f"Tracked: {len(active_ids)}",
                (20, 140),
                background=(30, 30, 30)
            )

            draw_label(
                frame,
                f"Unique IDs: {len(unique_ids)}",
                (20, 175),
                background=(30, 30, 30)
            )

            # Display zone occupancy
            for index, zone in enumerate(zones):

                draw_label(
                    frame,
                    f"{zone.name}: {zone_counts[zone.name]} people",
                    (20, 210 + index * 35),
                    background=(30, 30, 30),
                    text_color=zone.color
                )

            # Display video timestamp
            draw_label(
                frame,
                f"Video Time: {video_timestamp:.2f}s",
                (20, 210 + len(zones) * 35),
                background=(30, 30, 30)
            )

            # Update performance metrics
            elapsed = time.perf_counter() - start_time
            monitor.update(elapsed)

            # Display FPS
            draw_label(
                frame,
                f"FPS: {monitor.fps:.1f}",
                (20, 35),
                background=(30, 30, 30),
                text_color=(0, 255, 255),
                font_scale=0.8
            )

            # Display person count
            draw_label(
                frame,
                f"People: {person_count}",
                (20, 70),
                background=(30, 30, 30),
                font_scale=0.8
            )

            # Display processing latency
            draw_label(
                frame,
                f"Latency: {monitor.latency:.1f} ms",
                (20, 105),
                background=(30, 30, 30),
                font_scale=0.8
            )

            # Display annotated video
            cv2.imshow("VisionTrack AI", frame)

            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("t"):
                SHOW_TRAJECTORY = not SHOW_TRAJECTORY

            elif key == ord("m"):
                SHOW_MOVEMENT_INFO = not SHOW_MOVEMENT_INFO

            elif key == ord("k"):
                SHOW_KNEE_ANGLE = not SHOW_KNEE_ANGLE

    finally:

        # Release application resources
        cap.release()
        cv2.destroyAllWindows()

        # Finalize active zone visits
        dwell_tracker.finalize()

        # Print zone analytics
        print("\n===== Zone Analytics =====")

        for key, duration in sorted(
            dwell_tracker.total_dwell.items()
        ):

            track_id, zone_name = key

            print(
                f"ID {track_id} | "
                f"{zone_name} | "
                f"Dwell: {duration:.2f}s"
            )

        # Print active trajectory summaries
        print("\n===== Active Trajectory Summary =====")

        for track_id in sorted(trajectory_tracker.histories):

            distance = trajectory_tracker.get_distance(
                track_id
            )

            points = trajectory_tracker.get_points(
                track_id
            )

            print(
                f"ID {track_id} | "
                f"Distance: {distance:.2f}px | "
                f"Trail points: {len(points)}"
            )

        # Print tracking summary
        print("\n===== Tracking Summary =====")

        print("Unique tracking IDs:", len(unique_ids))
        print("Zone events:", len(dwell_tracker.events))

        # Print performance summary
        print("\n===== Performance Summary =====")

        print("Total frames:", monitor.total_frames)
        print("Measured frames:", monitor.measured_frames)
        print(f"Average FPS: {monitor.average_fps:.2f}")
        print(f"Recent latency: {monitor.latency:.2f} ms")

        print("\nVisionTrack AI stopped")


if __name__ == "__main__":
    main()
