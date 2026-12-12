from src.behavior import BehaviorAnalyzer


def test_temporal_smoothing():

    analyzer = BehaviorAnalyzer()

    analyzer.smooth(1, "Standing", 0.0)
    analyzer.smooth(1, "Standing", 0.1)

    result = analyzer.smooth(
        1, "Walking", 0.2
    )

    assert result == "Standing"


def test_independent_ids():

    analyzer = BehaviorAnalyzer()

    analyzer.smooth(1, "Walking", 0.0)
    analyzer.smooth(2, "Sitting", 0.0)

    assert analyzer.smooth(
        1, "Walking", 0.1
    ) == "Walking"

    assert analyzer.smooth(
        2, "Sitting", 0.1
    ) == "Sitting"


def test_history_cleanup():

    analyzer = BehaviorAnalyzer()

    analyzer.smooth(1, "Standing", 0.0)

    analyzer.cleanup(6.0)

    assert 1 not in analyzer.history


def test_walking_behavior():

    analyzer = BehaviorAnalyzer()

    analyzer.update(
        1, (100, 100, 200, 300), None, 0.0
    )

    result = analyzer.update(
        1, (150, 100, 250, 300), None, 0.6
    )

    assert result == "Walking"


def test_untracked_person():

    analyzer = BehaviorAnalyzer()

    result = analyzer.update(
        None, (100, 100, 200, 300), None, 0.0
    )

    assert result == "Unknown"