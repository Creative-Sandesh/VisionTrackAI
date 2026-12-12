
class EventState:

    def __init__(self):

        # Store per-track event state
        self.previous_actions = {}
        self.last_seen = {}
        self.extended_alerts = set()

    def observe(self, track_id, timestamp):

        # Check whether this is a new track session
        is_new = track_id not in self.last_seen

        self.last_seen[track_id] = timestamp

        return is_new

    def action_changed(self, track_id, action):

        # Retrieve previous behavior
        previous = self.previous_actions.get(
            track_id
        )

        if previous == action:
            return False, previous

        # Update behavior state
        self.previous_actions[track_id] = action

        return True, previous

    def should_alert(
        self,
        track_id,
        zone_name,
        current_dwell,
        threshold
    ):

        key = (track_id, zone_name)

        # Ignore visits below the threshold
        if current_dwell < threshold:
            return False

        # Prevent repeated alerts
        if key in self.extended_alerts:
            return False

        self.extended_alerts.add(key)

        return True

    def reset_zone(self, track_id, zone_name):

        # Allow alerts during future visits
        self.extended_alerts.discard(
            (track_id, zone_name)
        )

    def expired_tracks(self, timestamp, timeout=5.0):

        # Identify inactive tracks
        return [
            track_id
            for track_id, last_seen
            in self.last_seen.items()
            if timestamp - last_seen > timeout
        ]

    def remove(self, track_id):

        # Remove expired track state
        self.previous_actions.pop(track_id, None)
        self.last_seen.pop(track_id, None)

        self.extended_alerts = {
            key
            for key in self.extended_alerts
            if key[0] != track_id
        }
