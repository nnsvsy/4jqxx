import csv
from pathlib import Path

submission_path = Path("submission.csv")

print(f"Checking submission file: {submission_path}")
print(f"File size: {submission_path.stat().st_size} bytes")

with submission_path.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print(f"Total prediction rows: {len(rows)}")

class_ids = set()
image_ids = set()
valid_coords = 0
invalid_coords = 0

for row in rows:
    class_id = int(row['class_id'])
    if 0 <= class_id <= 14:
        class_ids.add(class_id)
    else:
        print(f"Invalid class_id: {class_id} in {row['image_id']}")

    x_center = float(row['x_center'])
    y_center = float(row['y_center'])
    width = float(row['width'])
    height = float(row['height'])
    confidence = float(row['confidence'])

    if 0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= width <= 1 and 0 <= height <= 1 and 0 <= confidence <= 1:
        valid_coords += 1
    else:
        invalid_coords += 1

    image_ids.add(row['image_id'])

print(f"Unique images: {len(image_ids)}")
print(f"Valid class_ids: {sorted(class_ids)}")
print(f"Valid coordinate rows: {valid_coords}")
print(f"Invalid coordinate rows: {invalid_coords}")

if invalid_coords == 0 and all(0 <= c <= 14 for c in class_ids):
    print("\n✓ Submission file format is VALID!")
else:
    print("\n✗ Submission file has issues!")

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

print("\nClass distribution:")
class_counts = {}
for row in rows:
    cid = int(row['class_id'])
    class_counts[cid] = class_counts.get(cid, 0) + 1

for cid in sorted(class_counts.keys()):
    name = class_names.get(cid, f"Unknown {cid}")
    print(f"  {cid:2d} ({name:18}): {class_counts[cid]:5d} predictions")