import sys
import os
from pathlib import Path

log_path = "diagnosis_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("DIAGNOSIS - Analyzing Dataset and Model")
write_log("=" * 60)

# Check dataset structure
write_log("\n1. Dataset Analysis:")
train_labels = list(Path("train/labels").glob("*.txt"))
val_labels = list(Path("val/labels").glob("*.txt"))
test_images = list(Path("test/images").glob("*.jpg"))

write_log(f"  Train labels: {len(train_labels)}")
write_log(f"  Val labels: {len(val_labels)}")
write_log(f"  Test images: {len(test_images)}")

# Check class distribution
class_counts = {}
for label_path in train_labels + val_labels:
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 1:
                cls = int(parts[0])
                class_counts[cls] = class_counts.get(cls, 0) + 1

write_log("\n2. Class Distribution:")
class_names = {
    0: "Green Light",
    1: "Red Light",
    2: "Speed Limit 10",
    3: "Speed Limit 100",
    4: "Speed Limit 110",
    5: "Speed Limit 120",
    6: "Speed Limit 20",
    7: "Speed Limit 30",
    8: "Speed Limit 40",
    9: "Speed Limit 50",
    10: "Speed Limit 60",
    11: "Speed Limit 70",
    12: "Speed Limit 80",
    13: "Speed Limit 90",
    14: "Stop"
}

total = sum(class_counts.values())
for cid in sorted(class_counts.keys()):
    name = class_names.get(cid, f"Unknown {cid}")
    count = class_counts[cid]
    percentage = (count / total) * 100
    write_log(f"  {cid:2d} {name:20} : {count:5d} ({percentage:.1f}%)")

# Check model performance
write_log("\n3. Model Validation:")
try:
    from ultralytics import YOLO
    model = YOLO("runs/detect/runs/train/traffic_signs/weights/best.pt")
    results = model.val(data="data.yaml", conf=0.01, verbose=False)
    write_log(f"  mAP50: {results.box.map:.4f}")
    write_log(f"  mAP50-95: {results.box.map50_95:.4f}")
    write_log(f"  Precision: {results.box.p:.4f}")
    write_log(f"  Recall: {results.box.r:.4f}")
except Exception as e:
    write_log(f"  Validation failed: {e}")

write_log("\n4. Checking for YOLOv8s trained model:")
v8s_model = Path("runs/train/yolov8s_traffic_signs/weights/best.pt")
if v8s_model.exists():
    write_log(f"  ✓ YOLOv8s model exists: {v8s_model}")
else:
    write_log(f"  ✗ YOLOv8s model not found")

write_log("\nDiagnosis complete!")