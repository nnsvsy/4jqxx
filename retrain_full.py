import sys
from ultralytics import YOLO
from pathlib import Path

log_path = "retraining_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("RETRAINING WITH YOLOv8s - FULL EPOCHS")
write_log("=" * 60)

model = YOLO("yolov8s.pt")
write_log("YOLOv8s model loaded")

write_log("\nStarting full training with 50 epochs...")
write_log("Configuration:")
write_log("  Model: YOLOv8s")
write_log("  Epochs: 50")
write_log("  Batch: 4")
write_log("  Image size: 640")
write_log("  Optimizer: AdamW")
write_log("  Learning rate: cosine schedule")
write_log("  Patience: 20")

results = model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/train",
    name="yolov8s_full",
    exist_ok=True,
    patience=20,
    mosaic=1.0,
    mixup=0.1,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    lr0=0.01,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=5.0,
    cos_lr=True,
    optimizer="AdamW",
    dropout=0.05,
    val=True,
    save=True,
    verbose=True,
)

write_log("\nTraining completed!")
write_log(f"Final mAP50: {results.box.map:.4f}")
write_log(f"Final mAP50-95: {results.box.map50_95:.4f}")
write_log(f"Final precision: {results.box.p:.4f}")
write_log(f"Final recall: {results.box.r:.4f}")

print("Training complete!")