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
from src.event_logger import EventLogger
from src.event_state import EventState
from src.video_writer import AnnotatedVideoWriter

from src.config import AppConfig
from src.logger import setup_logger
from src.resources import ResourceManager
from src.shutdown import ShutdownHandler

def export_zone_events(dwell_tracker, logger, state, cursor):
    # Export each zone transition once.
    for event in dwell_tracker.events[cursor:]:
        track_id = event["track_id"]
        zone = event["zone"]
        kind = event["event"]
        if kind == "exit":
            state.reset_zone(track_id, zone)
        logger.log(
            event=f"zone_{kind}", timestamp=event["timestamp"],
            track_id=track_id, zone=zone,
            dwell_time_sec=event.get("dwell_time_sec"),
            reason=event.get("reason")
        )
    return len(dwell_tracker.events)


def run_pipeline(config: AppConfig):

    logger = setup_logger(
        log_dir=config.resolve_path(config.get("logging", "directory", "logs")),
        level=config.get("logging", "level", "INFO")
    )

    # Load application settings
    video_path = str(config.video_path)

    FRAME_SIZE = config.frame_size

    LOITERING_THRESHOLD = config.get(
        "dwell", "loitering_threshold"
    )

    SHOW_KNEE_ANGLE = config.get(
        "visualization", "show_knee_angle"
    )

    SHOW_TRAJECTORY = config.get(
        "visualization", "show_trajectory"
    )

    SHOW_MOVEMENT_INFO = config.get(
        "visualization", "show_movement_info"
    )

    SAVE_VIDEO = config.get(
        "video", "save_video"
    )

    SHOW_DISPLAY = config.get(
        "video", "display"
    )

    TRACK_TIMEOUT = config.get(
        "tracking", "timeout"
    )

    APP_NAME = config.get(
        "application", "name"
    )



    # Initialize application modules
    detector = PersonDetector(
        model_path=str(
            config.resolve_path(
                config.get("model", "path")
            )
        ),
        confidence=config.get("model", "confidence"),
        image_size=config.get("model", "image_size"),
        iou=config.get("model", "iou")
    )

    # Initialize performance monitoring
    monitor = PerformanceMonitor()

    # Initialize behavior analysis
    behavior_analyzer = BehaviorAnalyzer(
        smoothing_seconds=config.get(
            "behavior", "smoothing_seconds"
        ),
        walking_threshold=config.get(
            "behavior", "walking_threshold"
        )
    )

    # Initialize trajectory tracking
    trajectory_tracker = TrajectoryTracker(
        max_points=config.get(
            "trajectory", "max_points"
        ),
        min_distance=config.get(
            "trajectory", "min_distance"
        ),
        max_gap=config.get(
            "trajectory", "max_gap"
        )
    )

    # Initialize dwell analytics
    dwell_tracker = DwellTracker(
        missing_timeout=config.get(
            "dwell", "missing_timeout"
        )
    )


    # Define virtual zones
    # Initialize configured zones
    zones = [
        Zone(
            name=zone["name"],
            points=zone["points"],
            color=tuple(zone["color"])
        )
        for zone in config.zones
    ]

    # Initialize video capture
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        logger.error("Unable to open video: %s", video_path)
        raise RuntimeError(f"Unable to open video: {video_path}")

    # Validate source FPS
    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if not math.isfinite(source_fps) or source_fps <= 0:
        cap.release()
        logger.error("Invalid source video FPS: %s", source_fps)
        raise RuntimeError("Invalid source video FPS")

    event_logger = None
    video_writer = None
    resources = ResourceManager(logger)
    resources.register("video_capture", cap.release)
    shutdown = ShutdownHandler()
    event_state = EventState()
    event_cursor = 0
    video_timestamp = 0.0
    status = "error"
    frame_index = 0
    unique_ids = set()

    logger.info("VisionTrack AI started")

    logger.info("Source FPS: %.2f", source_fps)

    logger.info("Processing pipeline initialized")

    try:
        shutdown.register()

        # Initialize session outputs.
        event_logger = EventLogger(
            output_dir=config.output_dir
        )

        if SAVE_VIDEO:
            video_writer = AnnotatedVideoWriter(
                event_logger.output_dir / "annotated_video.mp4",
                source_fps,
                FRAME_SIZE
            )
            resources.register("annotated_video_writer", video_writer.close)

        while True:

            if shutdown.stop_requested:
                status = "interrupted"
                logger.info("Shutdown requested")
                break

            start_time = time.perf_counter()

            # Read video frame
            success, frame = cap.read()

            if not success:
                status = "completed"
                break

            # Calculate video timestamp
            video_timestamp = frame_index / source_fps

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

            event_cursor = export_zone_events(
                dwell_tracker, event_logger, event_state, event_cursor
            )

            # Log expired tracks before deleting their histories.
            for expired_id in event_state.expired_tracks(
                video_timestamp, timeout=TRACK_TIMEOUT
            ):
                event_logger.log(
                    event="track_lost",
                    timestamp=event_state.last_seen[expired_id],
                    track_id=expired_id,
                    action=event_state.previous_actions.get(expired_id),
                    distance_px=trajectory_tracker.get_distance(expired_id),
                    reason="inactivity_timeout"
                )
                event_state.remove(expired_id)

            behavior_analyzer.cleanup(
                video_timestamp,
                timeout=TRACK_TIMEOUT
            )

            trajectory_tracker.cleanup(
                video_timestamp,
                timeout=TRACK_TIMEOUT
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
                current_zones = {}
                pending_alerts = []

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
                            event_state.reset_zone(track_id, zone.name)
                            continue

                        zone_counts[zone.name] += 1

                        # Calculate cumulative dwell
                        dwell_time = dwell_tracker.get_dwell(
                            track_id,
                            zone.name,
                            video_timestamp
                        )

                        current_zones[zone.name] = dwell_time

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

                            if event_state.should_alert(
                                track_id, zone.name, current_dwell,
                                LOITERING_THRESHOLD
                            ):
                                pending_alerts.append((zone.name, current_dwell))

                # Export zone transitions before behavior events.
                event_cursor = export_zone_events(
                    dwell_tracker, event_logger, event_state, event_cursor
                )

                if track_id is not None:
                    is_new = event_state.observe(track_id, video_timestamp)
                    changed, previous = event_state.action_changed(track_id, action)
                    event_data = dict(
                        timestamp=video_timestamp, track_id=track_id,
                        action=action, confidence=confidence, center=center,
                        distance_px=trajectory_tracker.get_distance(track_id)
                    )
                    if is_new:
                        event_logger.log(event="track_started", **event_data)
                    if changed:
                        for zone_name in current_zones or [None]:
                            event_logger.log(
                                event="behavior_change", zone=zone_name,
                                previous_action=previous,
                                dwell_time_sec=current_zones.get(zone_name),
                                **event_data
                            )
                    for zone_name, duration in pending_alerts:
                        event_logger.log(
                            event="extended_dwell", zone=zone_name,
                            dwell_time_sec=current_zones[zone_name],
                            reason=f"continuous_dwell={duration:.2f}s",
                            **event_data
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

            # Save fully annotated frame.
            if video_writer is not None:
                video_writer.write(frame)

            frame_index += 1

            # Display video when enabled
            if SHOW_DISPLAY:

                cv2.imshow(APP_NAME, frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    status = "stopped_by_user"
                    break

                elif key == ord("t"):
                    SHOW_TRAJECTORY = not SHOW_TRAJECTORY

                elif key == ord("m"):
                    SHOW_MOVEMENT_INFO = not SHOW_MOVEMENT_INFO

                elif key == ord("k"):
                    SHOW_KNEE_ANGLE = not SHOW_KNEE_ANGLE


    except KeyboardInterrupt:
        status = "interrupted"
        logger.info("Processing interrupted")
        raise

    except Exception:
        logger.exception("Processing pipeline failed")
        raise

    finally:

        # Release application resources
        shutdown.restore()
        resources.close()
        if SHOW_DISPLAY: 
            cv2.destroyAllWindows()

        # Finalize active zone visits
        dwell_tracker.finalize()

        if event_logger is not None:
            try:
                event_cursor = export_zone_events(
                    dwell_tracker, event_logger, event_state, event_cursor
                )
                # Preserve remaining track distances at session end.
                for track_id in event_state.last_seen:
                    event_logger.log(
                        event="track_ended",
                        timestamp=event_state.last_seen[track_id],
                        track_id=track_id,
                        action=event_state.previous_actions.get(track_id),
                        distance_px=trajectory_tracker.get_distance(track_id),
                        reason="session_end"
                    )
                event_logger.log(
                    event="session_end", timestamp=video_timestamp,
                    reason=status
                )
                event_logger.save_summary({
                    "application": "VisionTrack AI",
                    "session_id": event_logger.session_id,
                    "status": status,
                    "source_video": video_path,
                    "source_fps": float(source_fps),
                    "processed_frames": frame_index,
                    "video_duration_sec": round(frame_index / source_fps, 2),
                    "unique_tracking_ids": len(unique_ids),
                    "total_events": event_logger.event_count,
                    "zone_events": len(dwell_tracker.events),
                    "average_processing_fps": round(monitor.average_fps, 2),
                    "recent_latency_ms": round(monitor.latency, 2),
                    "frames_written": video_writer.frames_written if video_writer else 0
                })
            finally:
                event_logger.close()
            print(f"\nOutput directory: {event_logger.output_dir}")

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
