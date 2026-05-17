import sys
from ultralytics import YOLO
import time

print("=" * 60)
print("STARTING FULL TRAINING - 100 EPOCHS")
print("=" * 60)

model = YOLO("yolov8s.pt")
print("YOLOv8s model loaded")

print("\nTraining configuration:")
print("  Epochs: 100")
print("  Batch: 4")
print("  Patience: 0 (disabled)")
print("  Early stopping: disabled")

start_time = time.time()

results = model.train(
    data="data.yaml",
    epochs=100,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/train",
    name="full_training",
    exist_ok=True,
    patience=0,  # Disable early stopping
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

end_time = time.time()
training_time = end_time - start_time

print("\n" + "=" * 60)
print("TRAINING COMPLETED!")
print(f"Training time: {training_time:.2f} seconds")
print(f"Final mAP50: {results.box.map:.4f}")
print(f"Final mAP50-95: {results.box.map50_95:.4f}")
print(f"Final precision: {results.box.p:.4f}")
print(f"Final recall: {results.box.r:.4f}")
print("=" * 60)