
import pytest

from src.trajectory import TrajectoryTracker


def test_trajectory_creation():

    tracker = TrajectoryTracker()

    tracker.update(1, (100, 200), 0.0)

    assert tracker.get_points(1) == [
        (100, 200)
    ]


def test_movement_distance():

    tracker = TrajectoryTracker()

    tracker.update(1, (0, 0), 0.0)
    tracker.update(1, (3, 4), 0.1)

    assert tracker.get_distance(1) == pytest.approx(5.0)


def test_bounded_history():

    tracker = TrajectoryTracker(
        max_points=3,
        min_distance=1.0
    )

    for index in range(5):

        tracker.update(
            1,
            (index * 10, 0),
            index * 0.1
        )

    assert len(tracker.get_points(1)) == 3

    assert tracker.get_points(1)[0] == (20, 0)


def test_jitter_filtering():

    tracker = TrajectoryTracker(
        min_distance=3.0
    )

    tracker.update(1, (100, 100), 0.0)
    tracker.update(1, (101, 101), 0.1)

    assert len(tracker.get_points(1)) == 1

    assert tracker.get_distance(1) == 0.0


def test_independent_tracking_ids():

    tracker = TrajectoryTracker()

    tracker.update(1, (100, 100), 0.0)
    tracker.update(2, (500, 500), 0.0)

    assert tracker.get_points(1) == [(100, 100)]

    assert tracker.get_points(2) == [(500, 500)]


def test_occlusion_gap():

    tracker = TrajectoryTracker(
        max_gap=1.0
    )

    tracker.update(1, (100, 100), 0.0)
    tracker.update(1, (110, 100), 0.1)

    tracker.update(1, (500, 500), 2.0)

    assert tracker.get_points(1) == [(500, 500)]

    assert tracker.get_distance(1) == pytest.approx(10.0)


def test_direction():

    tracker = TrajectoryTracker()

    tracker.update(1, (100, 100), 0.0)
    tracker.update(1, (150, 100), 0.1)

    assert tracker.get_direction(1) == "Right"


def test_cleanup():

    tracker = TrajectoryTracker()

    tracker.update(1, (100, 100), 0.0)

    tracker.cleanup(6.0, timeout=5.0)

    assert 1 not in tracker.histories

    assert 1 not in tracker.last_seen

    assert 1 not in tracker.total_distances
