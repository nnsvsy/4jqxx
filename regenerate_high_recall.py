import csv
from pathlib import Path
from ultralytics import YOLO

model = YOLO("runs/detect/runs/train/traffic_signs/weights/best.pt")
test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])

print("Generating submission (conf=0.08, high recall)...")

with open("submission_high_recall.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"])
    
    count = 0
    for i, img_path in enumerate(image_paths):
        results = model.predict(str(img_path), conf=0.08, iou=0.5, max_det=100, verbose=False)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x, y, w, h = box.xywhn[0].tolist()
                    cls = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    writer.writerow([img_path.name, cls, round(x,6), round(y,6), round(w,6), round(h,6), round(conf,6)])
                    count += 1
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(image_paths)}, {count} predictions")

print(f"Done! {count} predictions in submission_high_recall.csv")