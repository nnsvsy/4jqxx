import sys
print(f"Python version: {sys.version}")
print(f"Python path: {sys.executable}")

try:
    from ultralytics import YOLO
    print("Successfully imported YOLO from ultralytics")
except Exception as e:
    print(f"Failed to import YOLO: {e}")
    sys.exit(1)

try:
    print("Creating YOLO model...")
    model = YOLO('yolov8n')
    print("Successfully created YOLO model")
except Exception as e:
    print(f"Failed to create YOLO model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nTesting inference on a single image...")
test_image = "test/images/000003_jpg.rf.8511b9c219dbf9799a6d58900b15917d.jpg"

try:
    results = model.predict(source=test_image, conf=0.5, save=False, verbose=True)
    print(f"Inference completed. Number of results: {len(results)}")
    
    if results[0].boxes is not None:
        print(f"Number of boxes detected: {len(results[0].boxes)}")
        for box in results[0].boxes:
            print(f"Class: {int(box.cls[0].item())}, Confidence: {float(box.conf[0].item())}")
    else:
        print("No boxes detected")
except Exception as e:
    print(f"Inference failed: {e}")
    import traceback
    traceback.print_exc()