import sys
import os
from pathlib import Path
import time

print("=" * 70)
print("EXTENDED TRAINING - EXISTING YOLOv8n (CONTINUED)")
print("=" * 70)

os.environ['YOLO_VERBOSE'] = 'True'

try:
    from ultralytics import YOLO
except ImportError as e:
    print(f"ERROR: Failed to import Ultralytics: {e}")
    sys.exit(1)

print("\n[1/3] Loading existing trained model...")
model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
model = YOLO(model_path)
print(f"✓ Loaded model from: {model_path}")

print("\n[2/3] Configuring extended training...")
results = model.train(
    data="data.yaml",
    epochs=30,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/continued",
    name="yolov8n_continued",
    exist_ok=True,
    patience=0,
    save=True,
    verbose=True,
    augment=True,
    mosaic=1.0,
    mixup=0.15,
    degrees=10.0,
    translate=0.15,
    scale=0.6,
    fliplr=0.5,
    lr0=0.001,
    lrf=0.01,
    cos_lr=True,
    optimizer="AdamW"
)

print("\n" + "=" * 70)
print("CONTINUED TRAINING COMPLETED!")
print("=" * 70)
print(f"Final mAP@0.5: {results.box.map:.4f}")

# Generate submission
print("\nGenerating submission...")
test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])

import csv
with open("submission_phase1.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"])
    
    for img_path in image_paths:
        results = model.predict(str(img_path), conf=0.15, iou=0.5, max_det=100, verbose=False)
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x, y, w, h = box.xywhn[0].tolist()
                    cls = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    writer.writerow([img_path.name, cls, round(x, 6), round(y, 6), round(w, 6), round(h, 6), round(conf, 6)])

print("\n✓ Submission saved: submission_phase1.csv")
print("\nPhase 1 completed!")