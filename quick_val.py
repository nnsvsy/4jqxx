from ultralytics import YOLO

model = YOLO("runs/detect/runs/train/traffic_signs/weights/best.pt")
results = model.val(data="data.yaml", conf=0.05, iou=0.5, verbose=True)