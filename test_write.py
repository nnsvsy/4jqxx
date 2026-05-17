import csv
from pathlib import Path

print("Testing file write...")

try:
    with Path("test_output.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"],
        )
        writer.writeheader()
        writer.writerow({
            "image_id": "test.jpg",
            "class_id": 0,
            "x_center": 0.5,
            "y_center": 0.5,
            "width": 0.1,
            "height": 0.1,
            "confidence": 0.9,
        })
    print("File written successfully!")
except Exception as e:
    print(f"Error writing file: {e}")
    import traceback
    traceback.print_exc()