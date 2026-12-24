#import Yolo
from ultralytics import YOLO

#load pre-trained Yolov8 Namo.Model

model = YOLO("yolov8n.pt")

#Display conformation
print("Yolov8n model loaded successfully!")
print("Model Name:", model.model_name if hasattr(model, 'model_name') else "Yolov8n Nano")
