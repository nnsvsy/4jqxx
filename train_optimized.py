import sys
import os
from pathlib import Path

log_path = "optimized_training_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("Optimized YOLOv8 Training")
write_log("=" * 60)

try:
    from ultralytics import YOLO
    write_log("Ultralytics imported")
except Exception as e:
    write_log(f"Import failed: {e}")
    sys.exit(1)

# Use larger model (YOLOv8s instead of YOLOv8n)
model = YOLO("yolov8s.pt")
write_log("YOLOv8s model loaded")

# Train with optimized parameters
write_log("Starting training...")
results = model.train(
    data="data.yaml",
    epochs=30,           # More epochs
    imgsz=640,
    batch=4,            # Keep batch size small for CPU
    device="cpu",
    workers=0,
    project="runs/train",
    name="traffic_signs_optimized",
    exist_ok=True,
    patience=10,        # Early stopping
    # Data augmentation
    mosaic=1.0,
    mixup=0.1,
    degrees=5.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    # Optimization
    lr0=0.01,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    cos_lr=True,        # Cosine learning rate
    # Save best model
    save=True,
    verbose=True,
)

write_log("Training completed!")
print("Training complete - check optimized_training_log.txt")