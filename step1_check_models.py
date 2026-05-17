import os
from pathlib import Path

print("=" * 70)
print("STEP 1: 检查所有可用模型")
print("=" * 70)

models = [
    "yolov8s.pt",
    "yolov8n.pt",
    "runs/detect/runs/train/traffic_signs/weights/best.pt",
    "runs/detect/runs/train/traffic_signs/weights/last.pt",
    "runs/detect/runs/train/traffic_signs_v4/weights/best.pt",
    "runs/detect/runs/train/quick_test/weights/best.pt"
]

print(f"\n{'Model Path':<50} {'Exists':<10} {'Size (MB)'}")
print("-" * 70)

for model_path in models:
    path = Path(model_path)
    if path.exists():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"{model_path:<50} {'YES':<10} {size_mb:>8.2f}")
    else:
        print(f"{model_path:<50} {'NO':<10}")

print("\n" + "=" * 70)
print("尝试加载最佳模型进行验证...")
print("=" * 70)

try:
    from ultralytics import YOLO

    # 尝试加载最好的训练模型
    best_trained = "runs/detect/runs/train/traffic_signs/weights/best.pt"
    print(f"\nLoading: {best_trained}")
    model = YOLO(best_trained)
    print("✓ Model loaded successfully!")

    # 验证模型性能
    print("\nRunning validation...")
    results = model.val(data="data.yaml", conf=0.1, verbose=False)
    print(f"\nmAP@0.5: {results.box.map:.4f}")
    print(f"mAP@0.5:0.95: {results.box.map50_95:.4f}")
    print(f"Precision: {results.box.p:.4f}")
    print(f"Recall: {results.box.r:.4f}")

except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()