import subprocess
import sys

cmd = [
    sys.executable,
    "-c",
    """
from ultralytics import YOLO
import os
os.environ['YOLO_VERBOSE'] = 'False'

model = YOLO('yolov8s.pt')

print('Starting training with 50 epochs...')
results = model.train(
    data='data.yaml',
    epochs=50,
    imgsz=640,
    batch=4,
    device='cpu',
    workers=0,
    project='runs/train',
    name='final_run',
    exist_ok=True,
    patience=30,
    lr0=0.01,
    cos_lr=True,
    optimizer='AdamW',
    val=True,
    save=True,
    verbose=False,
)

print(f'Training complete! mAP50: {results.box.map:.4f}')
"""
]

print("Starting training...")
process = subprocess.run(cmd, capture_output=True, text=True, cwd=r"d:\第四次")
print(f"Return code: {process.returncode}")
print(f"STDOUT: {process.stdout}")
print(f"STDERR: {process.stderr}")