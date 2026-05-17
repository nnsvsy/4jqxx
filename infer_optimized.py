import sys
import os
from pathlib import Path

log_path = "optimized_inference_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("Optimized Inference - Lower Confidence Threshold")
write_log("=" * 60)

try:
    from ultralytics import YOLO
    write_log("Ultralytics imported")
except Exception as e:
    write_log(f"Import failed: {e}")
    sys.exit(1)

model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
write_log(f"Loading model: {model_path}")

try:
    model = YOLO(model_path)
    write_log("Model loaded successfully")
except Exception as e:
    write_log(f"Model load failed: {e}")
    sys.exit(1)

import csv

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
write_log(f"Found {len(image_paths)} test images")

output_path = Path("submission_optimized.csv")
write_log(f"Writing results to {output_path}...")

total_predictions = 0
with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()

    for i, img_path in enumerate(image_paths):
        # Use much lower confidence threshold to get more predictions
        results = model.predict(
            source=str(img_path), 
            conf=0.001,          # Very low confidence threshold
            iou=0.45,           # Lower IoU threshold
            max_det=300,          # Max detections
            verbose=False,
            agnostic_nms=False,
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
            write_log(f"Processed {i + 1}/{len(image_paths)} images, {total_predictions} predictions")

write_log(f"COMPLETED! Total predictions: {total_predictions}")
print("Done! Check optimized_inference_log.txt")