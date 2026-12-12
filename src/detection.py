import logging
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results


class PersonDetector:
    def __init__(
        self,
        model_path="yolo11n-pose.pt",
        confidence=0.35,
        image_size=960,
        iou: float = 0.7,
    ):
        self.logger = logging.getLogger("visiontrack")
        try:
            self.device = 0 if torch.cuda.is_available() else "cpu"
        except RuntimeError as exc:
            self.logger.warning("CUDA detection failed; using CPU: %s", exc)
            self.device = "cpu"

        self.confidence = confidence
        self.image_size = image_size
        self.iou = iou
        self.half = self.device != "cpu"

        project_root = Path(__file__).resolve().parent.parent
        model_file = Path(model_path)
        if not model_file.is_absolute():
            model_file = project_root / model_file
        if not model_file.is_file():
            raise FileNotFoundError(f"Model weights not found: {model_file}")
        self.tracker_path = project_root / "configs" / "botsort.yaml"
        if not self.tracker_path.is_file():
            raise FileNotFoundError(
                f"Tracker configuration not found: {self.tracker_path}"
            )
        self.model = YOLO(str(model_file))

        self.logger.info("Model loaded: %s", model_file)
        self.logger.info("Inference device: %s; FP16: %s", self.device, self.half)

    def _predict(self, frame, tracking):
        options = {
            "source": frame,
            "device": self.device,
            "classes": [0],
            "conf": self.confidence,
            "imgsz": self.image_size,
            "iou": self.iou,
            "quantize": 16 if self.half else 32,
            "verbose": False,
        }
        try:
            if tracking:
                results = self.model.track(
                    persist=True, tracker=str(self.tracker_path), **options
                )
            else:
                results = self.model.predict(**options)
        except torch.cuda.OutOfMemoryError as exc:
            self.logger.exception("GPU out of memory during YOLO inference")
            raise RuntimeError(
                "GPU out of memory; lower model.image_size or use a smaller model"
            ) from exc
        except RuntimeError as exc:
            if self.device != "cpu":
                self.logger.exception("CUDA inference failed")
                raise RuntimeError(f"CUDA inference failed: {exc}") from exc
            raise
        if not results:
            raise RuntimeError("YOLO returned no result for the input frame")
        return results[0]

    def detect(self, frame: np.ndarray) -> Results:
        return self._predict(frame, tracking=False)

    def track(self, frame: np.ndarray) -> Results:
        return self._predict(frame, tracking=True)
