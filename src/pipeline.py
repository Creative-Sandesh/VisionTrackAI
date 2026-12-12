import math
import sys
import time
from pathlib import Path

import cv2

from src.actions import calculate_angle
from src.behavior import BehaviorAnalyzer
from src.config import AppConfig
from src.detection import PersonDetector
from src.dwell import DwellTracker
from src.event_logger import EventLogger
from src.event_state import EventState
from src.logger import setup_logger
from src.metrics import PerformanceMonitor
from src.pose import draw_keypoints, draw_skeleton
from src.profiler import StageProfiler
from src.resources import ResourceManager
from src.shutdown import ShutdownHandler
from src.trajectory import TrajectoryTracker
from src.video_writer import AnnotatedVideoWriter
from src.visualization import draw_label as render_label
from src.visualization import get_track_color
from src.zones import Zone


def export_zone_events(dwell_tracker, logger, state, cursor):
    # Export each zone transition once.
    while dwell_tracker.events:
        event = dwell_tracker.events[0]
        track_id = event["track_id"]
        zone = event["zone"]
        kind = event["event"]
        if kind == "exit":
            state.reset_zone(track_id, zone)
        logger.log(
            event=f"zone_{kind}",
            timestamp=event["timestamp"],
            track_id=track_id,
            zone=zone,
            dwell_time_sec=event.get("dwell_time_sec"),
            reason=event.get("reason"),
        )
        dwell_tracker.events.popleft()
    return dwell_tracker.event_count


def run_pipeline(config: AppConfig):

    logger = setup_logger(
        log_dir=config.resolve_path(config.get("logging", "directory", "logs")),
        level=config.get("logging", "level", "INFO"),
    )
    profiler = StageProfiler(
        enabled=config.get("profiling", "enabled", True),
        warmup_frames=config.get("profiling", "warmup_frames", 10),
        synchronize_cuda=config.get("profiling", "synchronize_cuda", True),
    )

    def timed(stage, function, *args, **kwargs):
        with profiler.measure(stage):
            return function(*args, **kwargs)

    def draw_label(*args, **kwargs):
        return timed("visualization", render_label, *args, **kwargs)

    # Load application settings
    video_path = str(config.video_path)
    if not Path(video_path).is_file():
        logger.error("Video file not found: %s", video_path)
        raise FileNotFoundError(f"Video file not found: {video_path}")

    FRAME_SIZE = config.frame_size
    MAX_FRAMES = config.get("video", "max_frames")

    LOITERING_THRESHOLD = config.get("dwell", "loitering_threshold")

    SHOW_KNEE_ANGLE = config.get("visualization", "show_knee_angle")

    SHOW_TRAJECTORY = config.get("visualization", "show_trajectory")

    SHOW_MOVEMENT_INFO = config.get("visualization", "show_movement_info")

    SAVE_VIDEO = config.get("video", "save_video")

    SHOW_DISPLAY = config.get("video", "display")

    TRACK_TIMEOUT = config.get("tracking", "timeout")

    APP_NAME = config.get("application", "name")

    # Initialize application modules
    detector = PersonDetector(
        model_path=str(config.resolve_path(config.get("model", "path"))),
        confidence=config.get("model", "confidence"),
        image_size=config.get("model", "image_size"),
        iou=config.get("model", "iou"),
    )

    # Initialize performance monitoring
    monitor = PerformanceMonitor(
        warmup_frames=config.get("profiling", "warmup_frames", 10)
    )

    # Initialize behavior analysis
    behavior_analyzer = BehaviorAnalyzer(
        smoothing_seconds=config.get("behavior", "smoothing_seconds"),
        walking_threshold=config.get("behavior", "walking_threshold"),
    )

    # Initialize trajectory tracking
    trajectory_tracker = TrajectoryTracker(
        max_points=config.get("trajectory", "max_points"),
        min_distance=config.get("trajectory", "min_distance"),
        max_gap=config.get("trajectory", "max_gap"),
    )

    # Initialize dwell analytics
    dwell_tracker = DwellTracker(missing_timeout=config.get("dwell", "missing_timeout"))

    # Define virtual zones
    # Initialize configured zones
    zones = [
        Zone(name=zone["name"], points=zone["points"], color=tuple(zone["color"]))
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
    expected_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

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
    warned_missing_pose = False
    warned_missing_ids = False

    logger.info("VisionTrack AI started")

    logger.info("Source FPS: %.2f", source_fps)

    logger.info("Processing pipeline initialized")

    try:
        shutdown.register()

        # Initialize session outputs.
        event_logger = EventLogger(
            output_dir=config.output_dir,
            profiler=profiler,
        )

        if SAVE_VIDEO:
            video_writer = AnnotatedVideoWriter(
                event_logger.output_dir / "annotated_video.mp4", source_fps, FRAME_SIZE
            )
            resources.register("annotated_video_writer", video_writer.close)

        while True:
            if shutdown.stop_requested:
                status = "interrupted"
                logger.info("Shutdown requested")
                break

            if MAX_FRAMES is not None and frame_index >= MAX_FRAMES:
                status = "completed"
                break

            start_time = time.perf_counter()
            profiler.start_frame()

            # Read video frame
            with profiler.measure("video_decoding"):
                success, frame = cap.read()

            if not success:
                profiler.discard_frame()
                if math.isfinite(expected_frames) and expected_frames > frame_index + 1:
                    raise RuntimeError(
                        f"Video decoding stopped at frame {frame_index} "
                        f"of approximately {int(expected_frames)}: {video_path}"
                    )
                status = "completed"
                break

            # Calculate video timestamp
            video_timestamp = frame_index / source_fps

            with profiler.measure("preprocessing"):
                frame = cv2.resize(frame, FRAME_SIZE)

            # Run detection, pose estimation and tracking
            with profiler.measure("inference_tracking"):
                result = detector.track(frame)

            with profiler.measure("gpu_to_cpu_transfer"):
                if result.boxes is None:
                    raise RuntimeError("YOLO returned no bounding-box container")
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.int().cpu().tolist()
                else:
                    track_ids = [None] * len(boxes)
                poses = (
                    result.keypoints.data.cpu().numpy()
                    if result.keypoints is not None
                    else None
                )

            person_count = len(boxes)
            if person_count and poses is None and not warned_missing_pose:
                logger.warning(
                    "Pose keypoints missing; pose-based actions are unavailable"
                )
                warned_missing_pose = True
            if (
                person_count
                and all(track_id is None for track_id in track_ids)
                and not warned_missing_ids
            ):
                logger.warning(
                    "Tracking IDs missing; per-person analytics are unavailable"
                )
                warned_missing_ids = True

            # Update tracking statistics
            active_ids = {track_id for track_id in track_ids if track_id is not None}

            unique_ids.update(active_ids)

            # Clean up inactive tracks
            timed(
                "zone_dwell_analytics",
                dwell_tracker.handle_missing,
                active_ids,
                video_timestamp,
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
                    reason="inactivity_timeout",
                )
                event_state.remove(expired_id)

            timed(
                "behavior_recognition",
                behavior_analyzer.cleanup,
                video_timestamp,
                timeout=TRACK_TIMEOUT,
            )

            timed(
                "trajectory_tracking",
                trajectory_tracker.cleanup,
                video_timestamp,
                timeout=TRACK_TIMEOUT,
            )

            # Initialize zone occupancy
            zone_counts = {zone.name: 0 for zone in zones}

            # Draw virtual zones
            for zone in zones:
                timed("visualization", zone.draw, frame)

            # Process each detected person
            for index, (bbox, confidence, track_id) in enumerate(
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
                    timed(
                        "trajectory_tracking",
                        trajectory_tracker.update,
                        track_id,
                        center,
                        video_timestamp,
                    )

                    # Draw movement trail
                    if SHOW_TRAJECTORY:
                        timed(
                            "trajectory_tracking",
                            trajectory_tracker.draw,
                            frame,
                            track_id,
                            color,
                        )

                    # Recognize human behavior
                    action = timed(
                        "behavior_recognition",
                        behavior_analyzer.update,
                        track_id=track_id,
                        bbox=bbox,
                        keypoints=person,
                        timestamp=video_timestamp,
                    )

                    # Calculate optional movement information
                    if SHOW_MOVEMENT_INFO:
                        movement = behavior_analyzer.motion.classify(track_id)

                        if movement == "Walking":
                            direction = trajectory_tracker.get_direction(track_id)
                        else:
                            direction = movement

                        distance = trajectory_tracker.get_distance(track_id)

                # Draw bounding box
                timed(
                    "visualization", cv2.rectangle, frame, (x1, y1), (x2, y2), color, 2
                )

                # Prepare tracking label
                if track_id is not None:
                    label = f"ID: {track_id} | Conf: {confidence:.2f}"
                else:
                    label = f"Untracked | Conf: {confidence:.2f}"

                draw_label(
                    frame, label, (x1, y1 - 5), background=color, text_color=(0, 0, 0)
                )

                # Draw human pose
                if person is not None:
                    timed("pose_processing", draw_skeleton, frame, person)
                    timed("pose_processing", draw_keypoints, frame, person)

                    # Optional knee angle visualization
                    if SHOW_KNEE_ANGLE:
                        left_hip = person[11]
                        left_knee = person[13]
                        left_ankle = person[15]

                        if min(left_hip[2], left_knee[2], left_ankle[2]) >= 0.5:
                            angle = calculate_angle(left_hip, left_knee, left_ankle)

                            if angle is not None:
                                draw_label(
                                    frame,
                                    f"{angle:.1f} deg",
                                    (int(left_knee[0]), int(left_knee[1])),
                                    background=(30, 30, 30),
                                    text_color=(0, 255, 255),
                                    font_scale=0.5,
                                )

                # Draw center point
                timed("visualization", cv2.circle, frame, center, 4, (255, 0, 0), -1)

                # Draw foot point
                timed(
                    "visualization", cv2.circle, frame, foot_point, 4, (0, 0, 255), -1
                )

                # Display recognized behavior
                draw_label(
                    frame,
                    f"Action: {action}",
                    (x1, y2 + 25),
                    background=(30, 30, 30),
                    text_color=(0, 255, 255),
                )

                # Initialize zone information
                zone_labels = []
                extended_dwell = False
                current_zones = {}
                pending_alerts = []

                # Update zone membership and dwell time
                if track_id is not None:
                    for zone in zones:
                        inside = timed(
                            "zone_dwell_analytics", zone.contains, foot_point
                        )

                        timed(
                            "zone_dwell_analytics",
                            dwell_tracker.update,
                            track_id,
                            zone.name,
                            inside,
                            video_timestamp,
                        )

                        if not inside:
                            event_state.reset_zone(track_id, zone.name)
                            continue

                        zone_counts[zone.name] += 1

                        # Calculate cumulative dwell
                        dwell_time = timed(
                            "zone_dwell_analytics",
                            dwell_tracker.get_dwell,
                            track_id,
                            zone.name,
                            video_timestamp,
                        )

                        current_zones[zone.name] = dwell_time

                        # Calculate continuous dwell
                        current_dwell = timed(
                            "zone_dwell_analytics",
                            dwell_tracker.get_current_dwell,
                            track_id,
                            zone.name,
                            video_timestamp,
                        )

                        zone_labels.append(f"{zone.name}: {dwell_time:.1f}s")

                        # Detect extended dwell
                        if current_dwell >= LOITERING_THRESHOLD:
                            extended_dwell = True

                            zone_labels.append(f"Extended: {current_dwell:.1f}s")

                            if event_state.should_alert(
                                track_id, zone.name, current_dwell, LOITERING_THRESHOLD
                            ):
                                pending_alerts.append((zone.name, current_dwell))

                # Export zone transitions before behavior events.
                event_cursor = export_zone_events(
                    dwell_tracker, event_logger, event_state, event_cursor
                )

                if track_id is not None:
                    is_new = event_state.observe(track_id, video_timestamp)
                    changed, previous = event_state.action_changed(track_id, action)
                    event_data = {
                        "timestamp": video_timestamp,
                        "track_id": track_id,
                        "action": action,
                        "confidence": confidence,
                        "center": center,
                        "distance_px": trajectory_tracker.get_distance(track_id),
                    }
                    if is_new:
                        event_logger.log(event="track_started", **event_data)
                    if changed:
                        for zone_name in current_zones or [None]:
                            event_logger.log(
                                event="behavior_change",
                                zone=zone_name,
                                previous_action=previous,
                                dwell_time_sec=current_zones.get(zone_name),
                                **event_data,
                            )
                    for zone_name, duration in pending_alerts:
                        event_logger.log(
                            event="extended_dwell",
                            zone=zone_name,
                            dwell_time_sec=current_zones[zone_name],
                            reason=f"continuous_dwell={duration:.2f}s",
                            **event_data,
                        )

                # Display zone analytics
                if zone_labels:
                    draw_label(
                        frame,
                        " | ".join(zone_labels),
                        (x1, y2 + 50),
                        background=((0, 100, 180) if extended_dwell else (30, 30, 30)),
                        text_color=(255, 255, 255),
                    )

                # Display movement direction and distance
                if SHOW_MOVEMENT_INFO and track_id is not None:
                    draw_label(
                        frame,
                        f"{direction} | {distance:.0f}px",
                        (x1, y2 + 75),
                        background=(30, 30, 30),
                        text_color=(255, 255, 255),
                        font_scale=0.5,
                    )

            # Display tracking statistics
            draw_label(
                frame, f"Tracked: {len(active_ids)}", (20, 140), background=(30, 30, 30)
            )

            draw_label(
                frame,
                f"Unique IDs: {len(unique_ids)}",
                (20, 175),
                background=(30, 30, 30),
            )

            # Display zone occupancy
            for index, zone in enumerate(zones):
                draw_label(
                    frame,
                    f"{zone.name}: {zone_counts[zone.name]} people",
                    (20, 210 + index * 35),
                    background=(30, 30, 30),
                    text_color=zone.color,
                )

            # Display video timestamp
            draw_label(
                frame,
                f"Video Time: {video_timestamp:.2f}s",
                (20, 210 + len(zones) * 35),
                background=(30, 30, 30),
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
                font_scale=0.8,
            )

            # Display person count
            draw_label(
                frame,
                f"People: {person_count}",
                (20, 70),
                background=(30, 30, 30),
                font_scale=0.8,
            )

            # Display processing latency
            draw_label(
                frame,
                f"Latency: {monitor.latency:.1f} ms",
                (20, 105),
                background=(30, 30, 30),
                font_scale=0.8,
            )

            # Save fully annotated frame.
            if video_writer is not None:
                with profiler.measure("video_encoding"):
                    video_writer.write(frame)

            frame_index += 1

            # Display video when enabled
            if SHOW_DISPLAY:
                with profiler.measure("display"):
                    cv2.imshow(APP_NAME, frame)
                    key = cv2.waitKey(1) & 0xFF
                profiler.end_frame()

                if key == ord("q"):
                    status = "stopped_by_user"
                    break

                elif key == ord("t"):
                    SHOW_TRAJECTORY = not SHOW_TRAJECTORY

                elif key == ord("m"):
                    SHOW_MOVEMENT_INFO = not SHOW_MOVEMENT_INFO

                elif key == ord("k"):
                    SHOW_KNEE_ANGLE = not SHOW_KNEE_ANGLE
            else:
                profiler.end_frame()

    except KeyboardInterrupt:
        status = "interrupted"
        logger.info("Processing interrupted")
        raise

    except Exception:
        logger.exception("Processing pipeline failed")
        raise

    finally:
        processing_failed = sys.exc_info()[0] is not None
        cleanup_errors = []
        try:
            shutdown.restore()
        except Exception:
            logger.exception("Failed to restore signal handlers")
            cleanup_errors.append("signal_handlers")
        cleanup_errors.extend(resources.close())
        if SHOW_DISPLAY:
            try:
                cv2.destroyAllWindows()
            except Exception:
                logger.exception("Failed to close OpenCV windows")
                cleanup_errors.append("display_windows")

        try:
            dwell_tracker.finalize()
        except Exception:
            logger.exception("Failed to finalize dwell visits")
            cleanup_errors.append("dwell_visits")
        if cleanup_errors:
            status = "error"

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
                        reason="session_end",
                    )
                event_logger.log(
                    event="session_end", timestamp=video_timestamp, reason=status
                )
            except Exception:
                logger.exception("Failed to write final events")
                cleanup_errors.append("final_events")
                status = "error"

            try:
                event_logger.close()
            except Exception:
                logger.exception("Failed to export event files")
                cleanup_errors.append("event_export")
                status = "error"

            try:
                profile_summary = profiler.summary()
                if profile_summary["measured_frames"]:
                    latency = profile_summary["average_frame_latency_ms"]
                    limit = config.get("performance", "warning_latency_ms", 200.0)
                    if latency > limit:
                        logger.warning(
                            "Average frame latency %.1f ms exceeds %.1f ms",
                            latency,
                            limit,
                        )
                peak_mb = profile_summary["gpu_memory"]["peak_allocated_mb"]
                memory_limit = config.get(
                    "performance", "warning_gpu_memory_mb", 7168.0
                )
                if peak_mb is not None and peak_mb > memory_limit:
                    logger.warning(
                        "Peak GPU allocation %.1f MB exceeds %.1f MB",
                        peak_mb,
                        memory_limit,
                    )

                event_logger.save_summary(
                    {
                        "application": "VisionTrack AI",
                        "session_id": event_logger.session_id,
                        "status": status,
                        "source_video": video_path,
                        "source_fps": float(source_fps),
                        "processed_frames": frame_index,
                        "video_duration_sec": round(frame_index / source_fps, 2),
                        "unique_tracking_ids": len(unique_ids),
                        "total_events": event_logger.event_count,
                        "zone_events": dwell_tracker.event_count,
                        "average_processing_fps": round(monitor.average_fps, 2),
                        "recent_latency_ms": round(monitor.latency, 2),
                        "frames_written": video_writer.frames_written
                        if video_writer
                        else 0,
                        "profiling": profile_summary,
                        "cleanup_errors": cleanup_errors,
                    }
                )
            except Exception:
                logger.exception("Failed to save session summary")
                cleanup_errors.append("session_summary")
                status = "error"
            logger.info("Output directory: %s", event_logger.output_dir)

        # Print zone analytics
        print("\n===== Zone Analytics =====")

        for key, duration in sorted(dwell_tracker.total_dwell.items()):
            track_id, zone_name = key

            print(f"ID {track_id} | {zone_name} | Dwell: {duration:.2f}s")

        # Print active trajectory summaries
        print("\n===== Active Trajectory Summary =====")

        for track_id in sorted(trajectory_tracker.histories):
            distance = trajectory_tracker.get_distance(track_id)

            points = trajectory_tracker.get_points(track_id)

            print(
                f"ID {track_id} | "
                f"Distance: {distance:.2f}px | "
                f"Trail points: {len(points)}"
            )

        # Print tracking summary
        print("\n===== Tracking Summary =====")

        print("Unique tracking IDs:", len(unique_ids))
        print("Zone events:", dwell_tracker.event_count)

        # Print performance summary
        print("\n===== Performance Summary =====")

        print("Total frames:", monitor.total_frames)
        print("Measured frames:", monitor.measured_frames)
        print(f"Average FPS: {monitor.average_fps:.2f}")
        print(f"Recent latency: {monitor.latency:.2f} ms")

        logger.info("VisionTrack AI stopped with status: %s", status)
        if (
            cleanup_errors
            and not processing_failed
            and config.get("resources", "fail_on_cleanup_error", True)
        ):
            raise RuntimeError("Session cleanup failed: " + ", ".join(cleanup_errors))

    return status
