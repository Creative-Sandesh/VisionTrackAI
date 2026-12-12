
import csv
import json

from src.utils import format_timestamp
from src.event_logger import EventLogger
from src.event_state import EventState


def test_timestamp_format():

    assert format_timestamp(74.5) == "00:01:14.50"

    assert format_timestamp(3600) == "01:00:00.00"

    assert format_timestamp(59.999) == "00:01:00.00"


def test_json_export(tmp_path):

    logger = EventLogger(tmp_path)

    logger.log(
        event="zone_entry",
        timestamp=5.0,
        track_id=1,
        zone="Zone A"
    )

    logger.close()

    with open(
        logger.json_path,
        encoding="utf-8"
    ) as file:

        events = json.load(file)

    assert len(events) == 1

    assert events[0]["track_id"] == 1

    assert events[0]["event"] == "zone_entry"


def test_csv_export(tmp_path):

    logger = EventLogger(tmp_path)

    logger.log(
        event="behavior_change",
        timestamp=10.0,
        track_id=2,
        action="Walking"
    )

    logger.close()

    with open(
        logger.csv_path,
        encoding="utf-8",
        newline=""
    ) as file:

        records = list(csv.DictReader(file))

    assert len(records) == 1

    assert records[0]["action"] == "Walking"


def test_behavior_deduplication():

    state = EventState()

    changed, previous = state.action_changed(
        1, "Standing"
    )

    assert changed is True
    assert previous is None

    changed, previous = state.action_changed(
        1, "Standing"
    )

    assert changed is False

    changed, previous = state.action_changed(
        1, "Walking"
    )

    assert changed is True
    assert previous == "Standing"


def test_extended_dwell_alert():

    state = EventState()

    assert state.should_alert(
        1, "Zone A", 10.0, 15.0
    ) is False

    assert state.should_alert(
        1, "Zone A", 15.0, 15.0
    ) is True

    assert state.should_alert(
        1, "Zone A", 20.0, 15.0
    ) is False


def test_alert_reset():

    state = EventState()

    state.should_alert(
        1, "Zone A", 15.0, 15.0
    )

    state.reset_zone(1, "Zone A")

    assert state.should_alert(
        1, "Zone A", 15.0, 15.0
    ) is True


def test_expired_tracks():

    state = EventState()

    state.observe(1, 0.0)

    assert state.expired_tracks(
        6.0, timeout=5.0
    ) == [1]

    state.remove(1)

    assert 1 not in state.last_seen


def test_independent_track_sessions():

    state = EventState()

    assert state.observe(1, 0.0) is True

    assert state.observe(1, 0.1) is False

    assert state.observe(2, 0.1) is True
