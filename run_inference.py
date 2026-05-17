import csv
import sys
from pathlib import Path

log_file = Path("inference_log.txt")
log = []

def log_msg(msg):
    log.append(msg)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")

log_msg("=" * 60)
log_msg("Traffic Sign Detection - Inference Script")
log_msg("=" * 60)

try:
    from ultralytics import YOLO
    log_msg("[OK] Ultralytics imported")
except Exception as e:
    log_msg(f"[FAIL] Cannot import ultralytics: {e}")
    sys.exit(1)

model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
if not Path(model_path).exists():
    model_path = "runs/detect/runs/train/quick_test/weights/best.pt"
    if not Path(model_path).exists():
        model_path = "yolov8n.pt"
        log_msg(f"[WARN] Custom model not found, using pretrained: {model_path}")
    else:
        log_msg(f"[INFO] Using model: {model_path}")
else:
    log_msg(f"[INFO] Using model: {model_path}")

try:
    model = YOLO(model_path)
    log_msg(f"[OK] Model loaded: {model_path}")
except Exception as e:
    log_msg(f"[FAIL] Cannot load model: {e}")
    sys.exit(1)

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
log_msg(f"[INFO] Found {len(image_paths)} test images")

output_path = Path("submission.csv")
log_msg(f"[INFO] Writing results to {output_path}...")

total_predictions = 0
with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()

    for i, img_path in enumerate(image_paths):
        results = model.predict(source=str(img_path), conf=0.01, verbose=False)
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
            log_msg(f"[INFO] Processed {i + 1}/{len(image_paths)} images, {total_predictions} predictions")

log_msg(f"[OK] Submission file created: {output_path}")
log_msg(f"[INFO] Total predictions: {total_predictions}")