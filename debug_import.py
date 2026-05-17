import sys
from pathlib import Path

log_file = Path("debug_log.txt")
with log_file.open("w", encoding="utf-8") as f:
    f.write("Script started\n")
    f.write(f"Python: {sys.version}\n")
    f.flush()

    try:
        f.write("Importing ultralytics...\n")
        f.flush()
        from ultralytics import YOLO
        f.write("Ultralytics imported successfully\n")
        f.flush()
    except Exception as e:
        f.write(f"Import failed: {e}\n")
        f.flush()
        sys.exit(1)

    try:
        f.write("Loading model...\n")
        f.flush()
        model = YOLO('yolov8n.pt')
        f.write("Model loaded successfully\n")
        f.flush()
    except Exception as e:
        f.write(f"Model load failed: {e}\n")
        f.flush()
        sys.exit(1)

    f.write("Script completed successfully\n")
    f.flush()

print("Script completed, check debug_log.txt")