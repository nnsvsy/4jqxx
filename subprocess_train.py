import subprocess
import sys

print("Starting training via subprocess...")

cmd = [
    sys.executable,
    "-c",
    """
import sys
from ultralytics import YOLO
print("Starting training...")
model = YOLO('yolov8n.pt')
results = model.train(data='data.yaml', epochs=5, imgsz=320, batch=2, device='cpu', workers=0, project='runs/train', name='traffic_signs_v4', exist_ok=True)
print("Training done!")
"""
]

process = subprocess.run(cmd, capture_output=True, text=True, cwd=r"d:\第四次")
print(f"Return code: {process.returncode}")
print(f"STDOUT: {process.stdout}")
print(f"STDERR: {process.stderr}")