
from collections import defaultdict, deque, Counter

from src.motion import MotionAnalyzer

from src.actions import (
    is_hand_raised,
    is_sitting,
    is_standing,
    is_reaching
)


class BehaviorAnalyzer:

    def __init__(
        self,
        smoothing_seconds=0.5,
        walking_threshold=0.15
    ):

        # Initialize motion analyzer
        self.motion = MotionAnalyzer(
            walking_threshold=walking_threshold
        )

        self.smoothing_seconds = smoothing_seconds

        # Store behavior history for each tracking ID
        self.history = defaultdict(deque)

    def classify_raw(self, track_id, keypoints):

        # Determine movement state
        movement = self.motion.classify(track_id)

        # Recognize upper-body actions
        if keypoints is not None:

            if is_hand_raised(keypoints) is True:
                return "Hand Raised"

            if is_reaching(keypoints) is True:
                return "Reaching"

        # Recognize walking
        if movement == "Walking":
            return "Walking"

        # Recognize body posture
        if keypoints is not None:

            if is_sitting(keypoints) is True:
                return "Sitting"

            if (
                movement == "Stationary"
                and is_standing(keypoints) is True
            ):
                return "Standing"

        # Handle stationary people with uncertain posture
        if movement == "Stationary":
            return "Stationary"

        # Insufficient information
        return "Unknown"

    def smooth(self, track_id, action, timestamp):

        # Retrieve behavior history
        history = self.history[track_id]

        # Reset history after an observation gap
        if history:

            gap = timestamp - history[-1][0]

            if gap > self.smoothing_seconds:
                history.clear()

        # Store current behavior prediction
        history.append((timestamp, action))

        # Remove expired predictions
        while (
            history
            and timestamp - history[0][0]
            > self.smoothing_seconds
        ):
            history.popleft()

        # Extract recent behavior labels
        actions = [
            item[1]
            for item in history
        ]

        # Apply majority voting
        counts = Counter(actions)

        return counts.most_common(1)[0][0]

    def update(
        self,
        track_id,
        bbox,
        keypoints,
        timestamp
    ):

        # Ignore detections without tracking IDs
        if track_id is None:
            return "Unknown"

        # Update movement history
        self.motion.update(
            track_id,
            bbox,
            timestamp
        )

        # Classify current behavior
        raw_action = self.classify_raw(
            track_id,
            keypoints
        )

        # Stabilize behavior predictions
        stable_action = self.smooth(
            track_id,
            raw_action,
            timestamp
        )

        return stable_action

    def cleanup(self, timestamp, timeout=5.0):

        # Remove expired tracking histories
        for track_id, history in list(
            self.history.items()
        ):

            if (
                not history
                or timestamp - history[-1][0] > timeout
            ):

                self.history.pop(track_id, None)

                self.motion.history.pop(
                    track_id,
                    None
                )
