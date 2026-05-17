from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n", help="Path to model or model name")
    parser.add_argument("--test-dir", default="test/images", help="Directory of test images")
    parser.add_argument("--output", default="submission.csv", help="Output CSV path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    print("Model loaded successfully")
    
    image_paths = sorted(
        [p for p in Path(args.test_dir).iterdir() if p.is_file()]
    )
    print(f"Found {len(image_paths)} test images")

    print("Starting inference...")
    results_list = model.predict(source=[str(p) for p in image_paths], conf=args.conf, save=False, verbose=False)
    
    print("Writing results to CSV...")
    with Path(args.output).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
        )
        writer.writeheader()
        for idx, result in enumerate(results_list):
            image_id = Path(result.path).name
            if result.boxes is not None:
                for box in result.boxes:
                    x_center, y_center, width, height = box.xywhn[0].tolist()
                    writer.writerow(
                        {
                            "image_id": image_id,
                            "class_id": int(box.cls[0].item()),
                            "x_center": x_center,
                            "y_center": y_center,
                            "width": width,
                            "height": height,
                            "confidence": float(box.conf[0].item()),
                        }
                    )
    print(f"Inference completed. Results saved to {args.output}")


if __name__ == "__main__":
    main()