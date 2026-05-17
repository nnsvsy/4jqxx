import sys
import os
from pathlib import Path

log_path = "v8s_training_full_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("YOLOv8s FULL TRAINING - MAXIMIZE mAP@0.5")
write_log("=" * 60)

try:
    from ultralytics import YOLO
    write_log("Ultralytics imported")
except Exception as e:
    write_log(f"Import failed: {e}")
    sys.exit(1)

# Use YOLOv8s (larger model)
model = YOLO("yolov8s.pt")
write_log("YOLOv8s model loaded")

write_log("Starting full training with YOLOv8s...")
write_log("Parameters:")
write_log("  - Model: YOLOv8s")
write_log("  - Epochs: 30")
write_log("  - Batch: 4")
write_log("  - Image size: 640")
write_log("  - Enhanced augmentation")

results = model.train(
    data="data.yaml",
    epochs=30,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/train",
    name="yolov8s_traffic_signs",
    exist_ok=True,
    patience=15,
    # Enhanced data augmentation
    mosaic=1.0,
    mixup=0.2,
    cutmix=0.15,
    degrees=15.0,
    translate=0.15,
    scale=0.6,
    shear=5.0,
    perspective=0.001,
    fliplr=0.5,
    flipud=0.2,
    hsv_h=0.02,
    hsv_s=0.8,
    hsv_v=0.5,
    erase=0.4,
    # Optimization
    lr0=0.01,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=5.0,
    cos_lr=True,
    optimizer="AdamW",
    # Regularization
    dropout=0.1,
    # Evaluation
    val=True,
    save=True,
    verbose=True,
)

write_log("\nTraining completed!")
write_log(f"Final mAP50: {results.box.map:.4f}")
write_log(f"Final mAP50-95: {results.box.map50_95:.4f}")
write_log(f"Final precision: {results.box.p:.4f}")
write_log(f"Final recall: {results.box.r:.4f}")

print("Training complete! Check v8s_training_full_log.txt")