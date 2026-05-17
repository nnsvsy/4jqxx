import sys
print("Step 1: Python info", flush=True)
print(f"Python executable: {sys.executable}", flush=True)
print(f"Python version: {sys.version}", flush=True)

print("Step 2: Importing torch...", flush=True)
try:
    import torch
    print(f"PyTorch version: {torch.__version__}", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
except Exception as e:
    print(f"Failed to import torch: {e}", flush=True)

print("Step 3: Importing YOLO...", flush=True)
try:
    from ultralytics import YOLO
    print("YOLO imported successfully", flush=True)
except Exception as e:
    print(f"Failed to import YOLO: {e}", flush=True)
    sys.exit(1)

print("Step 4: Loading model...", flush=True)
try:
    model = YOLO('yolov8n.pt')
    print("Model loaded successfully", flush=True)
except Exception as e:
    print(f"Failed to load model: {e}", flush=True)
    sys.exit(1)

test_image = "test/images/000003_jpg.rf.8511b9c219dbf9799a6d58900b15917d.jpg"
print(f"Step 5: Running inference on {test_image}...", flush=True)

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