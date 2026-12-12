
import cv2
import math

from collections import deque


class TrajectoryTracker:

    def __init__(
        self,
        max_points=90,
        min_distance=3.0,
        max_gap=1.0
    ):

        self.max_points = max_points
        self.min_distance = min_distance
        self.max_gap = max_gap

        # Store trajectory state for each ID
        self.histories = {}
        self.last_seen = {}
        self.total_distances = {}

    def update(self, track_id, center, timestamp):

        # Ignore untracked detections
        if track_id is None:
            return

        center = (
            int(center[0]),
            int(center[1])
        )

        # Initialize new track history
        if track_id not in self.histories:

            self.histories[track_id] = deque(
                maxlen=self.max_points
            )

            self.total_distances[track_id] = 0.0

        history = self.histories[track_id]

        previous_timestamp = self.last_seen.get(
            track_id
        )

        # Break trails after long observation gaps
        if previous_timestamp is not None:

            gap = timestamp - previous_timestamp

            if gap > self.max_gap:
                history.clear()

        self.last_seen[track_id] = timestamp

        # Store initial coordinate
        if not history:

            history.append(center)
            return

        previous_point = history[-1]

        # Calculate Euclidean displacement
        distance = math.hypot(
            center[0] - previous_point[0],
            center[1] - previous_point[1]
        )

        # Reduce small movements caused by jitter
        if distance < self.min_distance:
            return

        # Update trajectory and movement distance
        history.append(center)

        self.total_distances[track_id] += distance

    def draw(self, frame, track_id, color):

        history = self.histories.get(track_id)

        if not history or len(history) < 2:
            return

        points = list(history)

        total_points = len(points)

        # Connect historical coordinates
        for index in range(1, total_points):

            thickness = max(
                1,
                int(4 * index / (total_points - 1))
            )

            cv2.line(
                frame,
                points[index - 1],
                points[index],
                color,
                thickness,
                cv2.LINE_AA
            )

    def get_distance(self, track_id):

        # Return accumulated movement in pixels
        return self.total_distances.get(
            track_id,
            0.0
        )

    def get_direction(self, track_id):

        history = self.histories.get(track_id)

        if not history or len(history) < 2:
            return "Unknown"

        # Compare recent trajectory points
        start = history[max(0, len(history) - 5)]
        end = history[-1]

        dx = end[0] - start[0]
        dy = end[1] - start[1]

        distance = math.hypot(dx, dy)

        if distance < self.min_distance:
            return "Stationary"

        # Calculate image-space direction
        angle = math.degrees(
            math.atan2(-dy, dx)
        )

        directions = [
            "Right",
            "Up-Right",
            "Up",
            "Up-Left",
            "Left",
            "Down-Left",
            "Down",
            "Down-Right"
        ]

        index = int(
            ((angle + 22.5) % 360) // 45
        )

        return directions[index]

    def get_points(self, track_id):

        # Return a copy of stored coordinates
        return list(
            self.histories.get(track_id, [])
        )

    def cleanup(self, timestamp, timeout=5.0):

        # Identify inactive tracks
        expired_ids = [
            track_id
            for track_id, last_timestamp
            in self.last_seen.items()
            if timestamp - last_timestamp > timeout
        ]

        # Release expired trajectory state
        for track_id in expired_ids:

            self.histories.pop(track_id, None)

            self.last_seen.pop(track_id, None)

            self.total_distances.pop(track_id, None)
