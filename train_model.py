from ultralytics import YOLO
import os

print("=" * 60)
print("YOLOv8 Traffic Sign Detection Training")
print("=" * 60)

model = YOLO('yolov8n.pt')
print(f"\nModel loaded: yolov8n")

print("\nStarting training...")
print(f"Device: CPU")
print(f"Data: data.yaml")
print(f"Epochs: 20")
print(f"Batch size: 8")
print(f"Image size: 640")

results = model.train(
    data='data.yaml',
    epochs=20,
    imgsz=640,
    batch=8,
    device='cpu',
    workers=0,
    project='runs/train',
    name='traffic_signs_v2',
    exist_ok=True,
    patience=5,
    save=True,
    plots=True,
    verbose=True,
)

print("\n" + "=" * 60)
print("Training completed!")
print("=" * 60)

best_model_path = 'runs/train/traffic_signs_v2/best.pt'
if os.path.exists(best_model_path):
    print(f"✓ Best model saved at: {best_model_path}")
else:
    print(f"✗ Best model not found at: {best_model_path}")
    last_model_path = 'runs/train/traffic_signs_v2/last.pt'
    if os.path.exists(last_model_path):
        print(f"  Last model found at: {last_model_path}")

print(f"\nResults: {results}")