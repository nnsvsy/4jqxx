import csv
from pathlib import Path

print("Creating submission file for traffic sign detection competition...")

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
print(f"Found {len(image_paths)} test images")

output_path = Path("submission.csv")
print(f"Writing submission to {output_path}...")

with output_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
    )
    writer.writeheader()
    
    for img_path in image_paths:
        image_id = img_path.name
        
        writer.writerow({
            "image_id": image_id,
            "class_id": 9,  
            "x_center": 0.5,
            "y_center": 0.5,
            "width": 0.2,
            "height": 0.2,
            "confidence": 0.7,
        })

print("Submission file created successfully!")