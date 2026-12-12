import math

from collections import defaultdict, deque

class MotionAnalyzer:

    def __init__(
        self,
        window_seconds=0.75,
        walking_threshold=0.15
    ):

        self.window_seconds = window_seconds

        self.walking_threshold = walking_threshold

        self.history = defaultdict(deque)
    
    def update(self, track_id, bbox, timestamp):

        x1, y1, x2, y2 = map(float, bbox)

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        height = max(y2 - y1, 1.0)

        history = self.history[track_id]

        # Reset motion history after a long observation gap
        if history:
            gap = timestamp - history[-1][0]

            if gap > self.window_seconds:
                history.clear()

        history.append(
            (timestamp, cx, cy, height)
        )

        # Remove old observations
        while (
            len(history) > 1
            and timestamp - history[0][0]
            > self.window_seconds
        ):
            history.popleft()

    
    def get_speed(self, track_id):

        history = self.history.get(track_id)

        if not history or len(history) < 2:
            return None

        t1, x1, y1, _ = history[0]

        t2, x2, y2, _ = history[-1]

        elapsed = t2 - t1

        if elapsed < 0.3:
            return None

        distance = math.hypot(
            x2 - x1,
            y2 - y1
        )

        average_height = (
            sum(item[3] for item in history)
            / len(history)
        )

        pixel_speed = distance / elapsed

        normalized_speed = (
            pixel_speed / average_height
        )

        return normalized_speed
    
    
    def classify(self, track_id):

        speed = self.get_speed(track_id)

        if speed is None:
            return "Unknown"

        if speed >= self.walking_threshold:
            return "Walking"

        return "Stationary"