from copy import deepcopy

import pytest

from src.config import AppConfig


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("tracking", "timeout", -1),
        ("profiling", "warmup_frames", -1),
        ("video", "max_frames", 0),
        ("logging", "level", "TRACE"),
        ("model", "confidence", float("nan")),
    ],
)
def test_invalid_settings(section, key, value):
    config = AppConfig()
    config.set(section, key, value)
    with pytest.raises((ValueError, TypeError)):
        config.validate()


def test_invalid_polygon_coordinates():
    config = AppConfig()
    config.data["zones"] = deepcopy(config.zones)
    config.data["zones"][0]["points"][0] = [1280, 0]
    with pytest.raises(ValueError, match="Zone outside frame"):
        config.validate()


def test_invalid_yaml(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("video: [unterminated", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid YAML"):
        AppConfig(path)
