from ultralytics import YOLO
import sys

print("=" * 70)
print("FULL TRAINING - YOLOv8n 50 EPOCHS")
print("=" * 70)

try:
    model = YOLO("yolov8n.pt")
    print("✓ YOLOv8n model loaded")
except Exception as e:
    print(f"✗ Model load failed: {e}")
    sys.exit(1)

print("\nStarting training...")
results = model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/train",
    name="full_50ep",
    exist_ok=True,
    patience=10,
    save=True,
    verbose=True,
    lr0=0.01,
    lrf=0.01,
    cos_lr=True,
    optimizer="AdamW",
)

print("\n" + "=" * 70)
print("TRAINING COMPLETED!")
print("=" * 70)
print(f"mAP@0.5: {results.box.map:.4f}")
print(f"mAP50-95: {results.box.map50_95:.4f}")

with open("full_training_result.txt", "w") as f:
    f.write(f"mAP@0.5: {results.box.map:.4f}\n")
    f.write(f"mAP50-95: {results.box.map50_95:.4f}\n")

print("\n✓ Done!")