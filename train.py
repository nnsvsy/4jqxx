from ultralytics import YOLO

print("Starting training...")
model = YOLO('yolov8n')

results = model.train(
    data='data.yaml',
    epochs=10,
    imgsz=640,
    batch=4,
    device='cpu',
    workers=0,
    project='runs/train',
    name='traffic_signs',
    exist_ok=True,
)

print("Training completed!")
print(f"Results saved to runs/train/traffic_signs")