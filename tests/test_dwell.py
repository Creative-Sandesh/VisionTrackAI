import pytest

from src.dwell import DwellTracker


def test_single_visit():

    tracker = DwellTracker()

    tracker.update(1, "Zone A", True, 5.0)

    tracker.update(1, "Zone A", False, 15.0)

    assert tracker.get_dwell(
        1, "Zone A", 20.0
    ) == pytest.approx(10.0)


def test_multiple_visits():

    tracker = DwellTracker()

    tracker.update(1, "Zone A", True, 5.0)
    tracker.update(1, "Zone A", False, 15.0)

    tracker.update(1, "Zone A", True, 20.0)
    tracker.update(1, "Zone A", False, 28.0)

    assert tracker.get_dwell(
        1, "Zone A", 30.0
    ) == pytest.approx(18.0)


def test_temporary_occlusion():

    tracker = DwellTracker(
        missing_timeout=1.0
    )

    tracker.update(1, "Zone A", True, 5.0)

    tracker.handle_missing(set(), 5.5)

    assert (1, "Zone A") in tracker.active_visits


def test_lost_track():

    tracker = DwellTracker(
        missing_timeout=1.0
    )

    tracker.update(1, "Zone A", True, 5.0)
    tracker.update(1, "Zone A", True, 8.0)

    tracker.handle_missing(set(), 9.5)

    assert (1, "Zone A") not in tracker.active_visits

    assert tracker.get_dwell(
        1, "Zone A", 10.0
    ) == pytest.approx(3.0)


def test_no_duplicate_entry():

    tracker = DwellTracker()

    tracker.update(1, "Zone A", True, 5.0)
    tracker.update(1, "Zone A", True, 6.0)
    tracker.update(1, "Zone A", True, 7.0)

    assert len(tracker.events) == 1