import torch
import numpy as np
from pathlib import Path

from ultralytics import YOLO
from ultralytics.engine.results import Results

class PersonDetector:
    def __init__(self, model_path = "yolo11n-pose.pt", confidence = 0.35, image_size=960, iou:float =0.7) :
        self.device =( 
            0 if torch.cuda.is_available() else "cpu"
        )
        
        self.confidence = confidence
        self.image_size = image_size
        self.iou =iou
        self.half = self.device != "cpu"
        
        
        project_root = Path(__file__).resolve().parent.parent
        model_file = Path(model_path)
        if not model_file.is_absolute():
            model_file = project_root / model_file
        self.tracker_path = project_root / "configs" / "botsort.yaml"
        self.model = YOLO(str(model_file))
        
        print(f"Model loaded: {model_path}")
        print(f"Inference device: {self.device}")
        print(f"FP16 enabled: {self.half}")

    def detect(self, frame: np.ndarray) -> Results:
        results = self.model.predict(
            source=frame,
            device= self.device,
            classes=[0],
            conf=self.confidence,
            imgsz = self.image_size,
            iou=self.iou,
            quantize=16 if self.half else 32,
            verbose = False
        )
        return results[0]
    
    def track(self,frame:np.ndarray) -> Results:
        
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=str(self.tracker_path),
            device= self.device,
            classes=[0],
            conf=self.confidence,
            imgsz=self.image_size,
            iou=self.iou,
            quantize=16 if self.half else 32,
            verbose=False
        )
        return results[0]
        
