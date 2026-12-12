import json
import logging
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from src import pipeline
from src.config import AppConfig


class FakeCapture:
    def __init__(self, count=5):
        self.remaining = count
        self.count = count
        self.released = False

    def isOpened(self):
        return True

    def get(self, property_id):
        return 15.0 if property_id == cv2.CAP_PROP_FPS else float(self.count)

    def read(self):
        if not self.remaining:
            return False, None
        self.remaining -= 1
        return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self, **kwargs):
        self.index = 0

    def track(self, frame):
        index = self.index
        self.index += 1
        if index < 2:
            center = 1000 if index == 0 else 600
            boxes = torch.tensor([[center - 50, 200, center + 50, 400]])
            confidence = torch.tensor([0.9])
            ids = torch.tensor([1])
        else:
            boxes = torch.empty((0, 4))
            confidence = torch.empty(0)
            ids = None
        return SimpleNamespace(
            boxes=SimpleNamespace(xyxy=boxes, conf=confidence, id=ids),
            keypoints=None,
        )


@pytest.fixture
def fake_pipeline(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"fake source; VideoCapture is mocked")
    capture = FakeCapture()
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda path: capture)
    monkeypatch.setattr(pipeline, "PersonDetector", FakeDetector)
    monkeypatch.setattr("src.profiler.torch.cuda.is_available", lambda: False)
    config = AppConfig()
    config.set("video", "source", str(video))
    config.set("video", "display", False)
    config.set("video", "save_video", False)
    config.set("tracking", "timeout", 0.1)
    config.set("dwell", "missing_timeout", 0.1)
    config.set("profiling", "warmup_frames", 0)
    config.set("output", "directory", str(tmp_path / "output"))
    config.set("logging", "directory", str(tmp_path / "logs"))
    config.validate()
    yield config, capture, tmp_path
    logger = logging.getLogger("visiontrack")
    for handler in logger.handlers[:]:
        if getattr(handler, "_visiontrack_owned", False):
            logger.removeHandler(handler)
            handler.close()


def session_data(tmp_path):
    session = next((tmp_path / "output").iterdir())
    events = json.loads((session / "events.json").read_text(encoding="utf-8"))
    summary = json.loads((session / "summary.json").read_text(encoding="utf-8"))
    return session, events, summary


def test_zone_trajectory_and_event_outputs(fake_pipeline):
    config, capture, tmp_path = fake_pipeline
    pipeline.run_pipeline(config)
    session, events, summary = session_data(tmp_path)
    assert capture.released
    assert summary["status"] == "completed"
    assert summary["processed_frames"] == 5
    assert summary["zone_events"] == 4
    assert summary["total_events"] == len(events)
    assert summary["profiling"]["total_processed_frames"] == 5
    assert [event["zone"] for event in events if event["event"] == "zone_entry"] == [
        "Zone A",
        "Zone B",
    ]
    assert sum(event["event"] == "track_started" for event in events) == 1
    assert sum(event["event"] == "track_lost" for event in events) == 1
    assert any((event["distance_px"] or 0) > 0 for event in events)
    assert (session / "events.csv").is_file()
    assert (session / "events.jsonl").is_file()


def test_processing_failure_still_finalizes(fake_pipeline, monkeypatch):
    config, capture, tmp_path = fake_pipeline

    class BrokenDetector(FakeDetector):
        def track(self, frame):
            raise RuntimeError("inference broke")

    monkeypatch.setattr(pipeline, "PersonDetector", BrokenDetector)
    with pytest.raises(RuntimeError, match="inference broke"):
        pipeline.run_pipeline(config)
    _, events, summary = session_data(tmp_path)
    assert capture.released
    assert summary["status"] == "error"
    assert events[-1]["event"] == "session_end"


def test_invalid_video_rejected_before_model_load(fake_pipeline):
    config, _, tmp_path = fake_pipeline
    config.set("video", "source", str(tmp_path / "missing.mp4"))
    with pytest.raises(FileNotFoundError, match="Video file not found"):
        pipeline.run_pipeline(config)
    assert not (tmp_path / "output").exists()


def test_shutdown_writes_interrupted_summary(fake_pipeline, monkeypatch):
    config, capture, tmp_path = fake_pipeline

    class StopNow:
        stop_requested = True

        def register(self):
            pass

        def restore(self):
            pass

    monkeypatch.setattr(pipeline, "ShutdownHandler", StopNow)
    pipeline.run_pipeline(config)
    _, events, summary = session_data(tmp_path)
    assert capture.released
    assert summary["status"] == "interrupted"
    assert summary["processed_frames"] == 0
    assert events[-1]["event"] == "session_end"


def test_event_export_failure_marks_session_error(fake_pipeline, monkeypatch):
    config, capture, tmp_path = fake_pipeline

    def fail_export(self):
        raise OSError("export failed")

    monkeypatch.setattr(pipeline.EventLogger, "export_json", fail_export)
    with pytest.raises(RuntimeError, match="event_export"):
        pipeline.run_pipeline(config)
    session = next((tmp_path / "output").iterdir())
    summary = json.loads((session / "summary.json").read_text(encoding="utf-8"))
    assert capture.released
    assert summary["status"] == "error"
    assert "event_export" in summary["cleanup_errors"]
