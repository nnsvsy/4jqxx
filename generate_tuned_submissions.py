import csv
from pathlib import Path
from ultralytics import YOLO
import time

print("=" * 70)
print("GENERATING FINE-TUNED SUBMISSIONS")
print("=" * 70)

# 加载最佳可用模型
model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
print(f"Loading model: {model_path}")

try:
    model = YOLO(model_path)
    print("✓ Model loaded")
except Exception as e:
    print(f"✗ Model load failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
print(f"✓ Found {len(image_paths)} test images")

# 生成多个不同配置的提交
configs = [
    {"name": "submission_conf015.csv", "conf": 0.15, "iou": 0.5, "max_det": 80, "desc": "conf=0.15 balanced"},
    {"name": "submission_conf020.csv", "conf": 0.20, "iou": 0.5, "max_det": 60, "desc": "conf=0.20 precision"},
    {"name": "submission_conf010.csv", "conf": 0.10, "iou": 0.5, "max_det": 100, "desc": "conf=0.10 recall"},
    {"name": "submission_conf012.csv", "conf": 0.12, "iou": 0.45, "max_det": 90, "desc": "conf=0.12 tuned"},
]

for config in configs:
    print(f"\nGenerating: {config['desc']}")
    start_time = time.time()

    with open(config["name"], "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"])

        for img_path in image_paths:
            results = model.predict(
                str(img_path),
                conf=config["conf"],
                iou=config["iou"],
                max_det=config["max_det"],
                verbose=False
            )

            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        x, y, w, h = box.xywhn[0].tolist()
                        cls = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        writer.writerow([img_path.name, cls, round(x,6), round(y,6), round(w,6), round(h,6), round(conf,6)])

    elapsed = time.time() - start_time
    count = sum(1 for _ in open(config["name"], encoding="utf-8")) - 1
    print(f"  ✓ {count} predictions in {elapsed:.1f}s")

print("\n" + "=" * 70)
print("ALL SUBMISSIONS GENERATED!")
print("=" * 70)
print("\nFiles created:")
for config in configs:
    size = Path(config["name"]).stat().st_size / 1024
    count = sum(1 for _ in open(config["name"], encoding="utf-8")) - 1
    print(f"  - {config['name']} ({count} preds, {size:.1f} KB)")

# 复制最佳平衡版本到默认submission.csv
import shutil
shutil.copy("submission_conf015.csv", "submission.csv")
print("\n✓ Updated submission.csv with balanced version")