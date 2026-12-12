class DwellTracker:
    def __init__(self, missing_timeout=1.0):
        self.active_visits = {}

        self.total_dwell = {}

        self.events = []

        self.missing_timeout = missing_timeout      
    
    def enter(self, track_id, zone_name, timestamp):

        key = (track_id, zone_name)

        if key in self.active_visits:
            return

        self.active_visits[key] = {
            "entry_time": timestamp,
            "last_seen": timestamp
        }

        self.events.append({
            "event": "entry",
            "track_id": track_id,
            "zone": zone_name,
            "timestamp": timestamp
        }) 


    def exit(
        self,
        track_id,
        zone_name,
        timestamp,
        reason="observed_exit"
    ):

        key = (track_id, zone_name)

        if key not in self.active_visits:
            return

        visit = self.active_visits.pop(key)

        duration = max(
            0.0,
            timestamp - visit["entry_time"]
        )

        self.total_dwell[key] = (
            self.total_dwell.get(key, 0.0)
            + duration
        )

        self.events.append({
            "event": "exit",
            "track_id": track_id,
            "zone": zone_name,
            "timestamp": timestamp,
            "visit_dwell_sec": duration,
            "dwell_time_sec": self.total_dwell[key],
            "reason": reason
        })

    def update(
        self,
        track_id,
        zone_name,
        inside,
        timestamp
    ):

        key = (track_id, zone_name)

        if inside:

            if key not in self.active_visits:

                self.enter(
                    track_id,
                    zone_name,
                    timestamp
                )

            self.active_visits[key]["last_seen"] = (
                timestamp
            )

        elif key in self.active_visits:

            self.exit(
                track_id,
                zone_name,
                timestamp
            )


    def get_dwell(
        self,
        track_id,
        zone_name,
        timestamp
    ):

        key = (track_id, zone_name)

        total = self.total_dwell.get(key, 0.0)

        if key in self.active_visits:

            visit = self.active_visits[key]

            total += max(
                0.0,
                timestamp - visit["entry_time"]
            )

        return total

    def handle_missing(
        self,
        active_ids,
        timestamp
    ):

        for key, visit in list(
            self.active_visits.items()
        ):

            track_id, zone_name = key

            if track_id in active_ids:
                continue

            missing_duration = (
                timestamp - visit["last_seen"]
            )

            if missing_duration >= self.missing_timeout:

                self.exit(
                    track_id,
                    zone_name,
                    visit["last_seen"],
                    reason="track_lost"
                )

    def finalize(self):

        for key, visit in list(
            self.active_visits.items()
        ):

            track_id, zone_name = key

            self.exit(
                track_id,
                zone_name,
                visit["last_seen"],
                reason="session_end"
            )

    def get_current_dwell(
        self,
        track_id,
        zone_name,
        timestamp
    ):

        key = (track_id, zone_name)

        visit = self.active_visits.get(key)

        if visit is None:
            return 0.0

        return max(
            0.0,
            timestamp - visit["entry_time"]
        )