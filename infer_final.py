import sys
import os
from pathlib import Path

log_path = "final_optimization_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("FINAL OPTIMIZATION - MAXIMUM mAP@0.5")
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

output_path = Path("submission_final.csv")
write_log(f"Writing results to {output_path}...")

total_predictions = 0

# Use tuned parameters
best_conf = 0.005
best_iou = 0.45

write_log(f"Using tuned parameters: conf={best_conf}, iou={best_iou}")
write_log("Applying Test Time Augmentation (TTA)...")

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()

    for i, img_path in enumerate(image_paths):
        predictions = {}
        
        # Original image
        results = model.predict(source=str(img_path), conf=best_conf, iou=best_iou, max_det=300, verbose=False)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x_center, y_center, width, height = box.xywhn[0].tolist()
                    key = (int(box.cls[0].item()), round(x_center, 4), round(y_center, 4))
                    conf = float(box.conf[0].item())
                    if key not in predictions or conf > predictions[key]['conf']:
                        predictions[key] = {
                            'cls': int(box.cls[0].item()),
                            'x': x_center,
                            'y': y_center,
                            'w': width,
                            'h': height,
                            'conf': conf
                        }
        
        # Augmented inference
        results_aug = model.predict(source=str(img_path), conf=best_conf, iou=best_iou, max_det=300, verbose=False, augment=True)
        for result in results_aug:
            if result.boxes is not None:
                for box in result.boxes:
                    x_center, y_center, width, height = box.xywhn[0].tolist()
                    key = (int(box.cls[0].item()), round(x_center, 4), round(y_center, 4))
                    conf = float(box.conf[0].item())
                    if key not in predictions or conf > predictions[key]['conf']:
                        predictions[key] = {
                            'cls': int(box.cls[0].item()),
                            'x': x_center,
                            'y': y_center,
                            'w': width,
                            'h': height,
                            'conf': conf
                        }

        # Write all unique predictions
        for pred in predictions.values():
            writer.writerow({
                "image_id": img_path.name,
                "class_id": pred['cls'],
                "x_center": round(pred['x'], 6),
                "y_center": round(pred['y'], 6),
                "width": round(pred['w'], 6),
                "height": round(pred['h'], 6),
                "confidence": round(pred['conf'], 6),
            })
            total_predictions += 1

        if (i + 1) % 50 == 0:
            write_log(f"Processed {i + 1}/{len(image_paths)} images, {total_predictions} predictions")

write_log(f"COMPLETED! Total predictions: {total_predictions}")
print("Done! Check final_optimization_log.txt")