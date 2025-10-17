import os
from ultralytics import YOLO
import cv2

# --- Step 1: Automatically find latest training folder ---
runs_dir = os.path.join("runs", "detect")
latest_run = max([os.path.join(runs_dir, d) for d in os.listdir(runs_dir)], key=os.path.getmtime)
model_path = os.path.join(latest_run, "weights", "best.pt")

print(f"✅ Using latest trained model: {model_path}")

# --- Step 2: Load the YOLO model ---
model = YOLO(model_path)

# --- Step 3: Test on an image ---
# Change this to the path of your test image
test_image_path = "vehicle-detection-21/test/images/5d261c120fdeda6294b7cb8c98714b6c9ac50e26_jpg.rf.cedb552d3829b15a8d82a639a62c0c6c.jpg"

# Run prediction
results = model.predict(source=test_image_path, show=True, save=True, conf=0.5)

print("✅ Prediction complete! Results saved to:", results[0].save_dir)
