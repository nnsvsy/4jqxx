import sys
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")

try:
    from ultralytics import YOLO
    print("✓ Ultralytics imported successfully")
except Exception as e:
    print(f"✗ Failed to import ultralytics: {e}")
    sys.exit(1)

try:
    import torch
    print(f"✓ PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"✗ Failed to import torch: {e}")

try:
    model = YOLO('yolov8n.pt')
    print("✓ YOLOv8n model loaded successfully")
except Exception as e:
    print(f"✗ Failed to load YOLOv8n: {e}")
    print("  Will try to download...")
    try:
        model = YOLO('yolov8n')
        print("✓ YOLOv8n model downloaded and loaded")
    except Exception as e2:
        print(f"✗ Failed to load YOLOv8n: {e2}")

print("\nEnvironment check completed!")