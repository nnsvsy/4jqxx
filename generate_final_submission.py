from ultralytics import YOLO
import csv
from pathlib import Path

print("=" * 60)
print("FINAL SUBMISSION GENERATION")
print("=" * 60)

# Check available models
models = list(Path("runs").glob("**/best.pt"))
print("Available models:")
for m in models:
    print(f"  - {m}")

# Use the existing trained model
model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
print(f"\nUsing model: {model_path}")

model = YOLO(model_path)
print("Model loaded successfully")

# Run validation to check performance
print("\nRunning validation...")
results = model.val(data="data.yaml", conf=0.25, iou=0.5, verbose=False)
print(f"Validation mAP@0.5: {results.box.map:.4f}")
print(f"Validation Precision: {results.box.p:.4f}")
print(f"Validation Recall: {results.box.r:.4f}")

# Generate submission
print("\nGenerating submission file...")
test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
print(f"Found {len(image_paths)} test images")

with open("submission.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"])
    
    for i, img_path in enumerate(image_paths):
        results = model.predict(str(img_path), conf=0.25, iou=0.5, max_det=50, verbose=False)
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x, y, w, h = box.xywhn[0].tolist()
                    cls = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    writer.writerow([img_path.name, cls, round(x, 6), round(y, 6), round(w, 6), round(h, 6), round(conf, 6)])

        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(image_paths)} images")

print("\n✓ Submission file generated: submission.csv")