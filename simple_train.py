import sys
from ultralytics import YOLO

print("Starting training script...")
sys.stdout.flush()

try:
    model = YOLO("yolov8n.pt")
    print("Model loaded")
    sys.stdout.flush()
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit(1)

print("Starting training...")
sys.stdout.flush()

try:
    results = model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=4,
        device="cpu",
        workers=0,
        project="runs/train",
        name="new_training",
        exist_ok=True,
        patience=10,
        save=True,
        verbose=True,
    )
    print("Training completed")
    print(f"mAP@0.5: {results.box.map}")
except Exception as e:
    print(f"Error during training: {e}")
    sys.exit(1)

print("Script finished successfully")