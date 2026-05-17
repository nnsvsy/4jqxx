import sys
print("Test: Loading model...")

try:
    from ultralytics import YOLO
    print("✓ Ultralytics imported")
except Exception as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

try:
    model = YOLO("runs/detect/runs/train/traffic_signs/weights/best.pt")
    print("✓ Model loaded")
except Exception as e:
    print(f"✗ Model load failed: {e}")
    sys.exit(1)

try:
    print("Testing prediction...")
    results = model.predict("test/images/000003_jpg.rf.8511b9c219dbf9799a6d58900b15917d.jpg", verbose=False)
    print(f"✓ Prediction done, boxes: {len(results[0].boxes) if results[0].boxes is not None else 0}")
except Exception as e:
    print(f"✗ Prediction failed: {e}")
    sys.exit(1)

print("\nModel is working! Ready for training.")