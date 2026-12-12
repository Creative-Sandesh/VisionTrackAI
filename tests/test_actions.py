import numpy as np

from src.actions import is_hand_raised, is_reaching, is_sitting, is_standing


def pose():
    return np.zeros((17, 3), dtype=float)


def test_hand_raise_requires_visible_arms():
    points = pose()
    assert is_hand_raised(points) is None
    points[5] = [0, 100, 1]
    points[6] = [10, 100, 1]
    points[9] = [0, 50, 1]
    points[10] = [10, 150, 1]
    assert is_hand_raised(points) is True
    points[9, 1] = 150
    assert is_hand_raised(points) is False


def test_posture_and_reaching_geometry():
    points = pose()
    points[5] = [0, 0, 1]
    points[11] = [0, 10, 1]
    points[13] = [10, 10, 1]
    points[15] = [10, 20, 1]
    assert is_sitting(points) is True
    points[13] = [0, 20, 1]
    points[15] = [0, 30, 1]
    assert is_standing(points) is True
    points[7] = [10, 0, 1]
    points[9] = [20, 0, 1]
    assert is_reaching(points) is True
