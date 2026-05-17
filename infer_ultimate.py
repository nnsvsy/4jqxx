import sys
import os
from pathlib import Path
import csv

log_path = "ultimate_inference_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("ULTIMATE INFERENCE - MAXIMIZE mAP@0.5")
write_log("=" * 60)

try:
    from ultralytics import YOLO
    write_log("Ultralytics imported")
except Exception as e:
    write_log(f"Import failed: {e}")
    sys.exit(1)

# Try to load YOLOv8s model first, fallback to existing model
model_path = "runs/train/yolov8s_traffic_signs/weights/best.pt"
if not Path(model_path).exists():
    model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"

write_log(f"Loading model: {model_path}")

try:
    model = YOLO(model_path)
    write_log("Model loaded successfully")
except Exception as e:
    write_log(f"Model load failed: {e}")
    sys.exit(1)

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
write_log(f"Found {len(image_paths)} test images")

output_path = Path("submission_ultimate.csv")
write_log(f"Writing results to {output_path}...")

total_predictions = 0

# Multi-scale inference settings
scales = [0.5, 0.75, 1.0, 1.25, 1.5]
write_log(f"Using multi-scale inference with scales: {scales}")

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()

    for i, img_path in enumerate(image_paths):
        all_predictions = {}
        
        for scale in scales:
            imgsz = int(640 * scale)
            
            # Original inference
            results = model.predict(
                source=str(img_path),
                conf=0.001,
                iou=0.45,
                max_det=300,
                verbose=False,
                imgsz=imgsz,
            )
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        x_center, y_center, width, height = box.xywhn[0].tolist()
                        cls = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        
                        key = (cls, round(x_center, 4), round(y_center, 4))
                        if key not in all_predictions or conf > all_predictions[key]['conf']:
                            all_predictions[key] = {
                                'cls': cls,
                                'x': x_center,
                                'y': y_center,
                                'w': width,
                                'h': height,
                                'conf': conf
                            }
            
            # Augmented inference
            results_aug = model.predict(
                source=str(img_path),
                conf=0.001,
                iou=0.45,
                max_det=300,
                verbose=False,
                imgsz=imgsz,
                augment=True,
            )
            for result in results_aug:
                if result.boxes is not None:
                    for box in result.boxes:
                        x_center, y_center, width, height = box.xywhn[0].tolist()
                        cls = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        
                        key = (cls, round(x_center, 4), round(y_center, 4))
                        if key not in all_predictions or conf > all_predictions[key]['conf']:
                            all_predictions[key] = {
                                'cls': cls,
                                'x': x_center,
                                'y': y_center,
                                'w': width,
                                'h': height,
                                'conf': conf
                            }

        for pred in all_predictions.values():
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

        if (i + 1) % 20 == 0:
            write_log(f"Processed {i + 1}/{len(image_paths)} images, {total_predictions} predictions")

write_log(f"COMPLETED! Total predictions: {total_predictions}")
print("Done! Check ultimate_inference_log.txt")