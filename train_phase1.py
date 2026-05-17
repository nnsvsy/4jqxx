import sys
import os
from pathlib import Path
import time

print("=" * 70)
print("PHASE 1: EXTENDED YOLOv8s TRAINING - 100 EPOCHS")
print("=" * 70)

# Ensure environment variables for robustness
os.environ['YOLO_VERBOSE'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

try:
    from ultralytics import YOLO
except ImportError as e:
    print(f"ERROR: Failed to import Ultralytics: {e}")
    sys.exit(1)

print("\n[1/3] Initializing YOLOv8s model...")
model = YOLO("yolov8s.pt")
print("✓ YOLOv8s model loaded successfully")

print("\n[2/3] Configuring training parameters...")
training_config = {
    "data": "data.yaml",
    "epochs": 100,
    "imgsz": 640,
    "batch": 4,
    "device": "cpu",
    "workers": 0,
    "project": "runs/phase1",
    "name": "yolov8s_100ep",
    "exist_ok": True,
    "patience": 0,
    "save": True,
    "plots": True,
    "verbose": True,
    "augment": True,
    "mosaic": 1.0,
    "mixup": 0.1,
    "degrees": 10.0,
    "translate": 0.1,
    "scale": 0.5,
    "fliplr": 0.5,
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 5.0,
    "cos_lr": True,
    "optimizer": "AdamW"
}

print("Training configuration:")
for key, value in training_config.items():
    print(f"  {key}: {value}")

print("\n[3/3] Starting training...")
start_time = time.time()

try:
    results = model.train(**training_config)
    
    training_time = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("PHASE 1 TRAINING COMPLETED!")
    print("=" * 70)
    print(f"Training duration: {training_time:.2f} seconds")
    print(f"Final mAP@0.5: {results.box.map:.4f}")
    print(f"Final mAP@0.5:0.95: {results.box.map50_95:.4f}")
    print(f"Final precision: {results.box.p:.4f}")
    print(f"Final recall: {results.box.r:.4f}")
    
    # Save phase summary
    with open("phase1_summary.txt", "w") as f:
        f.write("PHASE 1 - YOLOv8s 100 EPOCHS\n")
        f.write(f"mAP@0.5: {results.box.map:.4f}\n")
        f.write(f"mAP@0.5:0.95: {results.box.map50_95:.4f}\n")
        f.write(f"Precision: {results.box.p:.4f}\n")
        f.write(f"Recall: {results.box.r:.4f}\n")
        
    print("\n✓ Summary saved to phase1_summary.txt")
    
except Exception as e:
    print(f"\nERROR during training: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nPhase 1 completed!")