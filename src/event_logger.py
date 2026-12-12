
import csv
import json

from pathlib import Path
from datetime import datetime

from src.utils import format_timestamp


class EventLogger:

    FIELDS = [
        "timestamp",
        "timestamp_sec",
        "event",
        "track_id",
        "zone",
        "action",
        "previous_action",
        "dwell_time_sec",
        "confidence",
        "center_x",
        "center_y",
        "distance_px",
        "reason"
    ]

    def __init__(self, output_dir="outputs"):

        # Create a unique session directory
        self.session_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        self.output_dir = (
            Path(output_dir) / self.session_id
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        # Define output paths
        self.json_path = self.output_dir / "events.json"
        self.jsonl_path = self.output_dir / "events.jsonl"
        self.csv_path = self.output_dir / "events.csv"

        self.event_count = 0
        self.closed = False

        # Open streaming output files
        self.jsonl_file = open(
            self.jsonl_path,
            "w",
            encoding="utf-8"
        )

        self.csv_file = open(
            self.csv_path,
            "w",
            newline="",
            encoding="utf-8"
        )

        self.csv_writer = csv.DictWriter(
            self.csv_file,
            fieldnames=self.FIELDS
        )

        self.csv_writer.writeheader()

    def log(
        self,
        event,
        timestamp,
        track_id=None,
        zone=None,
        action=None,
        previous_action=None,
        dwell_time_sec=None,
        confidence=None,
        center=None,
        distance_px=None,
        reason=None
    ):

        if self.closed:
            raise RuntimeError("Event logger is closed")

        # Build structured event record
        record = {
            "timestamp": format_timestamp(timestamp),
            "timestamp_sec": round(float(timestamp), 4),
            "event": event,
            "track_id": (
                int(track_id)
                if track_id is not None
                else None
            ),
            "zone": zone,
            "action": action,
            "previous_action": previous_action,
            "dwell_time_sec": (
                round(float(dwell_time_sec), 2)
                if dwell_time_sec is not None
                else None
            ),
            "confidence": (
                round(float(confidence), 4)
                if confidence is not None
                else None
            ),
            "center_x": (
                int(center[0])
                if center is not None
                else None
            ),
            "center_y": (
                int(center[1])
                if center is not None
                else None
            ),
            "distance_px": (
                round(float(distance_px), 2)
                if distance_px is not None
                else None
            ),
            "reason": reason
        }

        # Write JSON Lines record
        self.jsonl_file.write(
            json.dumps(record, ensure_ascii=False)
            + "\n"
        )

        # Write CSV record
        self.csv_writer.writerow(record)

        # Flush buffered data
        self.jsonl_file.flush()
        self.csv_file.flush()

        self.event_count += 1

        return record

    def export_json(self):

        # Convert JSON Lines into a JSON array
        with open(
            self.jsonl_path,
            "r",
            encoding="utf-8"
        ) as source:

            with open(
                self.json_path,
                "w",
                encoding="utf-8"
            ) as destination:

                destination.write("[\n")

                first = True

                for line in source:

                    if not line.strip():
                        continue

                    if not first:
                        destination.write(",\n")

                    record = json.loads(line)

                    destination.write(
                        json.dumps(
                            record,
                            indent=4,
                            ensure_ascii=False
                        )
                    )

                    first = False

                destination.write("\n]\n")

    def save_summary(self, summary):

        # Save session statistics
        summary_path = (
            self.output_dir / "summary.json"
        )

        with open(
            summary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4
            )

    def close(self):

        # Prevent duplicate finalization
        if self.closed:
            return

        self.jsonl_file.close()
        self.csv_file.close()

        self.closed = True

        # Generate standard JSON output
        self.export_json()
