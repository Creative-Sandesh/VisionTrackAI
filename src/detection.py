import torch
import numpy as np

from ultralytics import YOLO
from ultralytics.engine.results import Results

class PersonDetector:
    def __init__(self, model_path = "yolo11n.pt", confidence = 0.35, image_size=960, iou:float =0.7) :
        self.device =( 
            0 if torch.cuda.is_available() else "cpu"
        )
        
        self.confidence = confidence
        self.image_size = image_size
        self.iou =iou
        self.half = self.device != "cpu"
        
        
        self.model = YOLO(model_path)
        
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
            half = self.half,
            verbose = False
        )
        return results[0]
        