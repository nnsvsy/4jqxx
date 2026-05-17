import sys
import os

print("STEP 2: 开始系统性训练")
print("=" * 70)

try:
    from ultralytics import YOLO
    print("✓ Ultralytics imported")
except Exception as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# 使用已训练的最佳模型继续训练
model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
print(f"Loading model: {model_path}")

try:
    model = YOLO(model_path)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"✗ Model load failed: {e}")
    sys.exit(1)

print("\nStarting extended training (50 epochs)...")
print("This will take a while, please wait...")

results = model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/train",
    name="extended_v2",
    exist_ok=True,
    patience=0,
    save=True,
    verbose=False,
    lr0=0.005,
    lrf=0.01,
    cos_lr=True,
    optimizer="AdamW",
)

print("\n" + "=" * 70)
print("TRAINING COMPLETED!")
print("=" * 70)
print(f"Final mAP@0.5: {results.box.map:.4f}")
print(f"Final mAP50-95: {results.box.map50_95:.4f}")
print(f"Precision: {results.box.p:.4f}")
print(f"Recall: {results.box.r:.4f}")

# 保存结果
with open("training_result.txt", "w") as f:
    f.write(f"mAP@0.5: {results.box.map:.4f}\n")
    f.write(f"mAP50-95: {results.box.map50_95:.4f}\n")
    f.write(f"Precision: {results.box.p:.4f}\n")
    f.write(f"Recall: {results.box.r:.4f}\n")

print("\n✓ Results saved to training_result.txt")