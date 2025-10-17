from ultralytics import YOLO

# Load YOLOv8 Nano model (lightweight and fast)
model = YOLO("yolov8n.pt")

# Train model
model.train(
    data="vehicle-detection-21/data.yaml",  # dataset path
    epochs=10,                              # reduced for faster training
    imgsz=640,
    batch=16,
    name="train",
    project="runs/detect",
)
