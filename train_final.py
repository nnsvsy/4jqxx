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
    sys.exit(1)

print("\nStarting training...")
results = model.train(
    data='data.yaml',
    epochs=10,
    imgsz=640,
    batch=4,
    device='cpu',
    workers=0,
    project='runs/train',
    name='traffic_signs_v3',
    exist_ok=True,
    verbose=True,
)

print("\n✓ Training completed!")
print(f"Results: {results}")

best_model_path = 'runs/train/traffic_signs_v3/best.pt'
import os
if os.path.exists(best_model_path):
    print(f"✓ Best model saved at: {best_model_path}")
else:
    print(f"✗ Best model not found")