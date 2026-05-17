import sys
import os
from pathlib import Path

log_path = "val_tuning_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("Validation Parameter Tuning")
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

# Test different confidence thresholds on validation set
best_map = 0
best_conf = 0.01

write_log("\nTesting different confidence thresholds:")
for conf in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2]:
    results = model.val(data="data.yaml", conf=conf, verbose=False)
    map50 = results.box.map
    write_log(f"conf={conf:.3f} -> mAP50={map50:.4f}")
    
    if map50 > best_map:
        best_map = map50
        best_conf = conf

write_log(f"\nBest confidence threshold: {best_conf:.3f} with mAP50={best_map:.4f}")

# Test different IoU thresholds with best confidence
write_log("\nTesting different IoU thresholds with best conf:")
best_iou = 0.45
best_map_iou = 0

for iou in [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]:
    results = model.val(data="data.yaml", conf=best_conf, iou=iou, verbose=False)
    map50 = results.box.map
    write_log(f"iou={iou:.2f} -> mAP50={map50:.4f}")
    
    if map50 > best_map_iou:
        best_map_iou = map50
        best_iou = iou

write_log(f"\nBest IoU threshold: {best_iou:.2f} with mAP50={best_map_iou:.4f}")
write_log(f"\nFinal best parameters: conf={best_conf:.3f}, iou={best_iou:.2f}")

print("Tuning complete - check val_tuning_log.txt")