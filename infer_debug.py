import csv
import sys
from pathlib import Path

print("Step 1: Importing YOLO...")
try:
    from ultralytics import YOLO
    print("Successfully imported YOLO")
except Exception as e:
    print(f"Failed to import YOLO: {e}")
    sys.exit(1)

print("\nStep 2: Loading YOLO model...")
try:
    model = YOLO('yolov8n')
    print("Successfully loaded YOLO model")
except Exception as e:
    print(f"Failed to load YOLO model: {e}")
    sys.exit(1)

print("\nStep 3: Getting test images...")
test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
print(f"Found {len(image_paths)} test images")

if len(image_paths) == 0:
    print("No test images found!")
    sys.exit(1)

print("\nStep 4: Running inference on first 5 images...")
test_images = [str(p) for p in image_paths[:5]]
try:
    results = model.predict(source=test_images, conf=0.01, save=False, verbose=False)
    print(f"Successfully ran inference on {len(results)} images")
    
    total_boxes = 0
    for i, result in enumerate(results):
        image_id = Path(result.path).name
        num_boxes = len(result.boxes) if result.boxes is not None else 0
        total_boxes += num_boxes
        print(f"  Image {i+1}: {image_id} - {num_boxes} boxes detected")
    
    print(f"\nTotal boxes detected: {total_boxes}")
    
    if total_boxes == 0:
        print("\nWARNING: No boxes detected in test images!")
        print("This could be because the pre-trained YOLOv8n model doesn't know traffic sign classes")
        print("You need to train a custom model on the traffic sign dataset")
        
except Exception as e:
    print(f"Failed to run inference: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nStep 5: Writing submission file...")
output_path = Path("submission.csv")
try:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
        )
        writer.writeheader()
        print("  Wrote header")
        
        if total_boxes > 0:
            for result in results:
                image_id = Path(result.path).name
                if result.boxes is not None:
                    for box in result.boxes:
                        x_center, y_center, width, height = box.xywhn[0].tolist()
                        writer.writerow({
                            "image_id": image_id,
                            "class_id": int(box.cls[0].item()),
                            "x_center": round(x_center, 6),
                            "y_center": round(y_center, 6),
                            "width": round(width, 6),
                            "height": round(height, 6),
                            "confidence": round(float(box.conf[0].item()), 6),
                        })
            print(f"  Wrote {total_boxes} detections")
        else:
            print("  No detections to write")
    
    print(f"Successfully wrote submission file: {output_path}")
    
except Exception as e:
    print(f"Failed to write submission file: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)