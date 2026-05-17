import sys
import os
from pathlib import Path

log_path = "single_inference_log.txt"

def write_log(msg):
    with open(log_path, "a") as f:
        f.write(msg + "\n")
        f.flush()

write_log("Starting single image inference test")

try:
    from ultralytics import YOLO
    write_log("Ultralytics imported")
except Exception as e:
    write_log(f"Import failed: {e}")
    sys.exit(1)

model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
write_log(f"Loading model: {model_path}")

try:
    model = YOLO(model_path)
    write_log("Model loaded successfully")
except Exception as e:
    write_log(f"Model load failed: {e}")
    sys.exit(1)

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
test_image = str(image_paths[0])
write_log(f"Test image: {test_image}")

write_log("Running prediction...")
try:
    results = model.predict(source=test_image, conf=0.01, verbose=False)
    write_log(f"Prediction completed! Results: {len(results)}")
    if len(results) > 0:
        result = results[0]
        write_log(f"Boxes: {result.boxes}")
        if result.boxes is not None:
            write_log(f"Number of boxes: {len(result.boxes)}")
        else:
            write_log("No boxes detected")
except Exception as e:
    write_log(f"Prediction failed: {e}")
    import traceback
    traceback.print_exc()
    write_log(str(traceback.format_exc()))

write_log("Test complete")
print("Done! Check single_inference_log.txt")