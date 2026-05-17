import sys
import csv
from pathlib import Path
from ultralytics import YOLO

print("=" * 60)
print("HIGH RECALL INFERENCE - IMPROVED DETECTION")
print("=" * 60)

model = YOLO("runs/detect/runs/train/traffic_signs/weights/best.pt")
print("Model loaded successfully")

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
print(f"Found {len(image_paths)} test images")

output_path = Path("submission_high_recall.csv")

# Use lower confidence threshold for higher recall
conf_threshold = 0.10

print(f"\nUsing confidence threshold: {conf_threshold}")

total_predictions = 0

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()

    for i, img_path in enumerate(image_paths):
        results = model.predict(
            source=str(img_path),
            conf=conf_threshold,
            iou=0.5,
            max_det=100,
            verbose=False,
        )
        image_id = img_path.name

        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x_center, y_center, width, height = box.xywhn[0].tolist()
                    writer.writerow({
                        "image_id": image_id,
                        "class_id": int(box.cls[0].item()),
                        "x_center": round(x_center, 6),
                        "y_center": round(y_center, 6),
                        "width": round(width, 6),
                        "height": round(height, 6),
                        "confidence": round(float(box.conf[0].item()), 6),
                    })
                    total_predictions += 1

        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(image_paths)} images, {total_predictions} predictions")

print(f"\n✓ COMPLETED!")
print(f"Total predictions: {total_predictions}")

# Update submission.csv
import shutil
shutil.copy("submission_high_recall.csv", "submission.csv")
print("Updated submission.csv")