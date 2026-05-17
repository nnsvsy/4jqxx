from __future__ import annotations
import csv
import sys
from pathlib import Path

def main() -> None:
    print("=" * 60)
    print("Traffic Sign Detection - Using Trained Model")
    print("=" * 60)

    try:
        from ultralytics import YOLO
        print("[OK] Ultralytics imported")
    except Exception as e:
        print(f"[FAIL] Cannot import ultralytics: {e}")
        sys.exit(1)

    model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
    if not Path(model_path).exists():
        model_path = "runs/detect/runs/train/quick_test/weights/best.pt"
        if not Path(model_path).exists():
            model_path = "yolov8n.pt"
            print(f"[WARN] Custom model not found, using pretrained: {model_path}")
        else:
            print(f"[INFO] Using model: {model_path}")
    else:
        print(f"[INFO] Using model: {model_path}")

    try:
        model = YOLO(model_path)
        print(f"[OK] Model loaded: {model_path}")
    except Exception as e:
        print(f"[FAIL] Cannot load model: {e}")
        sys.exit(1)

    test_dir = Path("test/images")
    image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
    print(f"[INFO] Found {len(image_paths)} test images")

    output_path = Path("submission.csv")
    print(f"[INFO] Writing results to {output_path}...")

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

            if (i + 1) % 100 == 0:
                print(f"[INFO] Processed {i + 1}/{len(image_paths)} images, {total_predictions} predictions")

    print(f"[OK] Submission file created: {output_path}")
    print(f"[INFO] Total predictions: {total_predictions}")

if __name__ == "__main__":
    main()