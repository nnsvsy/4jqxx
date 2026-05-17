import sys
from ultralytics import YOLO

print("=" * 60)
print("MODEL PERFORMANCE ANALYSIS")
print("=" * 60)

model = YOLO("runs/detect/runs/train/traffic_signs/weights/best.pt")
print("Model loaded successfully")

print("\nRunning validation...")
results = model.val(data="data.yaml", conf=0.25, verbose=True)

print("\n" + "=" * 60)
print("Validation Results:")
print(f"mAP@0.5: {results.box.map:.4f}")
print(f"mAP@0.5:0.95: {results.box.map50_95:.4f}")
print(f"Precision: {results.box.p:.4f}")
print(f"Recall: {results.box.r:.4f}")
print("=" * 60)