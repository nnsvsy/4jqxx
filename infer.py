import csv
from pathlib import Path
from ultralytics import YOLO

print("Loading YOLO model...")
model = YOLO('yolov8n')
print("Model loaded successfully")

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
print(f"Found {len(image_paths)} test images")

output_path = Path("submission.csv")
print(f"Writing results to {output_path}...")

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()
    
    results = model.predict(source=[str(p) for p in image_paths], conf=0.01, save=False, verbose=False)
    
    for i, result in enumerate(results):
        image_id = Path(result.path).name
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
    
    print("Done!")