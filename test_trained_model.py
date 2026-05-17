import sys
import os

log_path = "test_trained_model_log.txt"
with open(log_path, "w") as f:
    f.write("1. Starting\n")
    f.flush()

try:
    from ultralytics import YOLO
    with open(log_path, "a") as f:
        f.write("2. Ultralytics imported\n")
        f.flush()
except Exception as e:
    with open(log_path, "a") as f:
        f.write(f"2. Import failed: {e}\n")
        f.flush()
    sys.exit(1)

model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
with open(log_path, "a") as f:
    f.write(f"3. Model path: {model_path}\n")
    f.flush()
    f.write(f"4. File exists: {os.path.exists(model_path)}\n")
    f.flush()

try:
    model = YOLO(model_path)
    with open(log_path, "a") as f:
        f.write("5. Model loaded successfully!\n")
        f.flush()
except Exception as e:
    with open(log_path, "a") as f:
        f.write(f"5. Model load failed: {e}\n")
        f.flush()
        import traceback
        traceback.print_exc()
        f.write(str(traceback.format_exc()) + "\n")
        f.flush()

with open(log_path, "a") as f:
    f.write("6. Test complete\n")
    f.flush()

print("Done - check test_trained_model_log.txt")