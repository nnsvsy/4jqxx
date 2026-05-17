import sys
import os
from pathlib import Path

log_path = "advanced_training_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("Advanced YOLOv8s Training - Full Optimization")
write_log("=" * 60)

try:
    from ultralytics import YOLO
    write_log("Ultralytics imported")
except Exception as e:
    write_log(f"Import failed: {e}")
    sys.exit(1)

# Use YOLOv8s (larger model than YOLOv8n)
model = YOLO("yolov8s.pt")
write_log("YOLOv8s model loaded")

write_log("Starting advanced training...")
results = model.train(
    data="data.yaml",
    epochs=50,                  # More epochs for better convergence
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/train",
    name="traffic_signs_v8s",
    exist_ok=True,
    patience=15,                # Early stopping with patience
    # Enhanced data augmentation
    mosaic=1.0,
    mixup=0.2,
    cutmix=0.1,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    shear=2.0,
    perspective=0.001,
    fliplr=0.5,
    flipud=0.2,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    erase=0.4,
    # Optimization settings
    lr0=0.01,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=5.0,
    cos_lr=True,                # Cosine learning rate schedule
    optimizer="AdamW",          # Better optimizer
    # Regularization
    dropout=0.1,
    # Evaluation
    val=True,
    save=True,
    verbose=True,
)

write_log("Advanced training completed!")
write_log(f"Final mAP50: {results.metrics.get('metrics/mAP50(B)', 'N/A')}")
print("Training complete - check advanced_training_log.txt")