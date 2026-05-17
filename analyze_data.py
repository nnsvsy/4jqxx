import os
from pathlib import Path
from collections import Counter

print("Analyzing training data...")

train_labels_dir = Path("train/labels")
label_files = sorted([p for p in train_labels_dir.iterdir() if p.suffix == '.txt'])

print(f"Found {len(label_files)} label files")

class_counts = Counter()
total_boxes = 0

for label_file in label_files:
    with label_file.open('r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines:
            if line.strip():
                class_id = int(line.strip().split()[0])
                class_counts[class_id] += 1
                total_boxes += 1

print(f"\nTotal bounding boxes: {total_boxes}")
print("\nClass distribution:")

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

for class_id, count in sorted(class_counts.items()):
    name = class_names.get(class_id, f"Unknown {class_id}")
    percentage = (count / total_boxes) * 100 if total_boxes > 0 else 0
    print(f"  {class_id:2d} ({name:18}): {count:5d} boxes ({percentage:5.2f}%)")
