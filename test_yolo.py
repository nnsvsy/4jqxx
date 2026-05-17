import sys
sys.path.insert(0, 'd:/第四次/ultralytics_repo')

from ultralytics import YOLO

def main():
    print("Step 1: Loading model...")
    model = YOLO('yolov8n')
    print("Model loaded successfully")
    
    print("\nStep 2: Starting training...")
    try:
        results = model.train(
            data='data.yaml',
            epochs=1,
            imgsz=640,
            batch=2,
            device='cpu',
            workers=0,
            project='runs/train',
            name='test_exp',
            exist_ok=True,
            verbose=True,
        )
        print("Training completed successfully")
        print(f"Results: {results}")
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()