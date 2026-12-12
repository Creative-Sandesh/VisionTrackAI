import numpy as np
import pytest
import torch

from src import detection


def test_missing_model_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(detection.torch.cuda, "is_available", lambda: False)
    with pytest.raises(FileNotFoundError, match="Model weights not found"):
        detection.PersonDetector(model_path=tmp_path / "absent.pt")


def test_empty_model_result_and_gpu_oom(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"mock model")
    monkeypatch.setattr(detection.torch.cuda, "is_available", lambda: False)

    class FakeModel:
        def track(self, **kwargs):
            return []

        def predict(self, **kwargs):
            raise torch.cuda.OutOfMemoryError("no memory")

    monkeypatch.setattr(detection, "YOLO", lambda path: FakeModel())
    detector = detection.PersonDetector(model_path=weights)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="no result"):
        detector.track(frame)
    with pytest.raises(RuntimeError, match="GPU out of memory"):
        detector.detect(frame)
