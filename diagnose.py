import sys
import os

print("Step 1: Python environment")
print(f"Python: {sys.executable}")
print(f"Version: {sys.version}")

print("\nStep 2: Import test")
try:
    import ultralytics
    print(f"✓ Ultralytics version: {ultralytics.__version__}")
except Exception as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

print("\nStep 3: PyTorch test")
try:
    import torch
    print(f"✓ PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"✗ PyTorch import failed: {e}")
    sys.exit(1)

print("\nStep 4: YOLO import")
try:
    from ultralytics import YOLO
    print("✓ YOLO imported successfully")
except Exception as e:
    print(f"✗ YOLO import failed: {e}")
    sys.exit(1)

print("\nStep 5: Model loading")
try:
    model = YOLO("yolov8n.pt")
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"✗ Model loading failed: {e}")
    sys.exit(1)

print("\nStep 6: Test prediction")
try:
    results = model.predict("test/images", conf=0.1, verbose=False)
    print(f"✓ Prediction done, images processed: {len(results)}")
except Exception as e:
    print(f"✗ Prediction failed: {e}")
    sys.exit(1)

print("\n✓ ALL TESTS PASSED! Ready for training.")