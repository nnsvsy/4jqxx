import sys
from ultralytics import YOLO

print("=" * 60)
print("MODEL PERFORMANCE CHECK")
print("=" * 60)

model_path = "runs/detect/runs/train/traffic_signs/weights/best.pt"
print(f"Model: {model_path}")

try:
    model = YOLO(model_path)
    print("Model loaded successfully")
    
    print("\nRunning validation...")
    results = model.val(data="data.yaml", conf=0.25, iou=0.5, verbose=False)
    
    print(f"\nmAP@0.5: {results.box.map:.4f}")
    print(f"mAP@0.5:0.95: {results.box.map50_95:.4f}")
    print(f"Precision: {results.box.p:.4f}")
    print(f"Recall: {results.box.r:.4f}")
    
    if results.box.map < 0.8:
        print("\n⚠️  WARNING: Model performance is low. Need better training.")
    else:
        print("\n✅ Model performance is good!")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()