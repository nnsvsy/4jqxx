import sys
import os

print("Testing inference...", flush=True)
sys.stdout.flush()

try:
    from ultralytics import YOLO
    print("Imported YOLO", flush=True)
    sys.stdout.flush()
except Exception as e:
    print(f"Import failed: {e}", flush=True)
    sys.exit(1)

try:
    model = YOLO('yolov8n.pt')
    print("Model loaded", flush=True)
    sys.stdout.flush()
except Exception as e:
    print(f"Model load failed: {e}", flush=True)
    sys.exit(1)

test_image = "test/images/000003_jpg.rf.8511b9c219dbf9799a6d58900b15917d.jpg"
print(f"Running inference on {test_image}...", flush=True)
sys.stdout.flush()

try:
    results = model.predict(source=test_image, conf=0.25, verbose=False)
    print(f"Inference done. Results: {len(results)}", flush=True)
    if len(results) > 0:
        result = results[0]
        if result.boxes is not None:
            print(f"Number of boxes: {len(result.boxes)}", flush=True)
        else:
            print("No boxes detected", flush=True)
except Exception as e:
    print(f"Inference failed: {e}", flush=True)
    import traceback
    traceback.print_exc()

print("Test complete.", flush=True)