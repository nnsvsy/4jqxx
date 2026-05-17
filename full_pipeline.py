import sys
import csv
import shutil
from pathlib import Path
from ultralytics import YOLO

print("=" * 60)
print("COMPLETE OPTIMIZATION - HIGH ACCURACY TARGET")
print("=" * 60)

# Step 1: Train the model
print("\nStep 1: Training YOLOv8s with full configuration")
model = YOLO("yolov8s.pt")

results = model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/train",
    name="high_accuracy",
    exist_ok=True,
    patience=20,
    mosaic=1.0,
    mixup=0.15,
    degrees=15.0,
    translate=0.15,
    scale=0.6,
    fliplr=0.5,
    hsv_h=0.02,
    hsv_s=0.8,
    hsv_v=0.5,
    lr0=0.01,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=5.0,
    cos_lr=True,
    optimizer="AdamW",
    dropout=0.05,
    val=True,
    save=True,
    verbose=False,
)

print(f"\nTraining completed!")
print(f"mAP@0.5: {results.box.map:.4f}")
print(f"mAP@0.5:0.95: {results.box.map50_95:.4f}")
print(f"Precision: {results.box.p:.4f}")
print(f"Recall: {results.box.r:.4f}")

# Step 2: Find optimal confidence threshold
print("\nStep 2: Finding optimal confidence threshold...")
best_map = 0
best_conf = 0.25

for conf in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]:
    val_results = model.val(data="data.yaml", conf=conf, iou=0.5, verbose=False)
    map50 = val_results.box.map
    print(f"conf={conf:.2f} -> mAP50={map50:.4f}")
    if map50 > best_map:
        best_map = map50
        best_conf = conf

print(f"\nBest confidence threshold: {best_conf:.2f} with mAP50={best_map:.4f}")

# Step 3: Generate submission
print("\nStep 3: Generating submission file...")
test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
print(f"Found {len(image_paths)} test images")

output_path = Path("submission.csv")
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
            print(f"Processed {i + 1}/{len(image_paths)} images, {total_predictions} predictions")

print(f"\n✓ COMPLETED!")
print(f"Total predictions: {total_predictions}")
print(f"Validation mAP@0.5: {best_map:.4f}")
print(f"Submission file: submission.csv")