import sys
import os

os.environ['YOLO_VERBOSE'] = 'False'
os.environ['OMP_NUM_THREADS'] = '1'

print("Starting training script...", flush=True)
sys.stdout.flush()

try:
    import multiprocessing
    multiprocessing.set_start_method('spawn', force=True)
    print("Set multiprocessing start method", flush=True)
except:
    pass

try:
    from ultralytics import YOLO
    print("Successfully imported YOLO", flush=True)
    sys.stdout.flush()
except Exception as e:
    print(f"Failed to import YOLO: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    print("Loading model...", flush=True)
    sys.stdout.flush()
    model = YOLO('yolov8n.pt')
    print("Model loaded successfully", flush=True)
    sys.stdout.flush()
except Exception as e:
    print(f"Failed to load model: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("Starting training...", flush=True)
sys.stdout.flush()

try:
    results = model.train(
        data='data.yaml',
        epochs=3,
        imgsz=320,
        batch=2,
        device='cpu',
        workers=0,
        project='runs/train',
        name='quick_test',
        exist_ok=True,
        verbose=False,
    )
    print("Training completed successfully!", flush=True)
except Exception as e:
    print(f"Training failed: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("Script finished.", flush=True)