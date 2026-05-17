import sys
import csv
from pathlib import Path

log_path = "smart_inference_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("SMART INFERENCE - OPTIMIZED FOR HIGH mAP@0.5")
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

# First, find optimal confidence threshold on validation set
write_log("\nFinding optimal confidence threshold...")
best_map = 0
best_conf = 0.01

for conf in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]:
    try:
        results = model.val(data="data.yaml", conf=conf, verbose=False)
        map50 = results.box.map
        write_log(f"conf={conf:.2f} -> mAP50={map50:.4f}")
        
        if map50 > best_map:
            best_map = map50
            best_conf = conf
    except Exception as e:
        write_log(f"Failed for conf={conf}: {e}")

write_log(f"\nBest confidence threshold: {best_conf:.2f} with mAP50={best_map:.4f}")

# Now run inference on test set with optimal parameters
test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
write_log(f"\nFound {len(image_paths)} test images")

output_path = Path("submission_smart.csv")
write_log(f"Writing results to {output_path}...")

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
            conf=best_conf,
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
            write_log(f"Processed {i + 1}/{len(image_paths)} images, {total_predictions} predictions")

write_log(f"\nCOMPLETED! Total predictions: {total_predictions}")
write_log(f"Used confidence threshold: {best_conf:.2f}")
print("Done! Check smart_inference_log.txt")