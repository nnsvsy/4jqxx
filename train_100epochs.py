import sys
from ultralytics import YOLO
from pathlib import Path

log_path = "full_training_log.txt"

def write_log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()

write_log("=" * 60)
write_log("FULL TRAINING - 100 EPOCHS")
write_log("=" * 60)

model = YOLO("yolov8s.pt")
write_log("YOLOv8s model loaded")

write_log("\nStarting training with 100 epochs...")
results = model.train(
    data="data.yaml",
    epochs=100,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/train",
    name="final_model",
    exist_ok=True,
    patience=30,
    mosaic=1.0,
    mixup=0.1,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    lr0=0.01,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=5.0,
    cos_lr=True,
    optimizer="AdamW",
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