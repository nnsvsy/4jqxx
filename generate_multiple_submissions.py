import csv
from pathlib import Path
from ultralytics import YOLO

print("=" * 70)
print("GENERATING OPTIMIZED SUBMISSIONS")
print("=" * 70)

model = YOLO("runs/detect/runs/train/traffic_signs/weights/best.pt")
print("✓ Model loaded")

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
print(f"✓ Found {len(image_paths)} test images")

# Strategy 1: High precision (conf=0.25)
print("\n[Strategy 1] High precision (conf=0.25)...")
with open("submission_high_precision.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"])
    
    for img_path in image_paths:
        results = model.predict(str(img_path), conf=0.25, iou=0.5, max_det=50, verbose=False)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x, y, w, h = box.xywhn[0].tolist()
                    cls = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    writer.writerow([img_path.name, cls, round(x,6), round(y,6), round(w,6), round(h,6), round(conf,6)])

# Strategy 2: High recall (conf=0.10)
print("\n[Strategy 2] High recall (conf=0.10)...")
with open("submission_high_recall.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"])
    
    for img_path in image_paths:
        results = model.predict(str(img_path), conf=0.10, iou=0.5, max_det=100, verbose=False)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x, y, w, h = box.xywhn[0].tolist()
                    cls = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    writer.writerow([img_path.name, cls, round(x,6), round(y,6), round(w,6), round(h,6), round(conf,6)])

# Strategy 3: Balanced (conf=0.18)
print("\n[Strategy 3] Balanced (conf=0.18)...")
with open("submission_balanced.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"])
    
    for img_path in image_paths:
        results = model.predict(str(img_path), conf=0.18, iou=0.5, max_det=75, verbose=False)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x, y, w, h = box.xywhn[0].tolist()
                    cls = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    writer.writerow([img_path.name, cls, round(x,6), round(y,6), round(w,6), round(h,6), round(conf,6)])

# Make balanced the default submission
import shutil
shutil.copy("submission_balanced.csv", "submission.csv")

print("\n" + "=" * 70)
print("COMPLETED!")
print("=" * 70)
print("Generated submissions:")
print("  - submission_high_precision.csv (conf=0.25)")
print("  - submission_high_recall.csv (conf=0.10)")
print("  - submission_balanced.csv (conf=0.18)")
print("  - submission.csv (default - balanced)")
print("\nYou can upload different versions and check which scores higher!")