"""
交通标志检测竞赛 - 主训练脚本
"""

from ultralytics import YOLO
import sys
import os

def train_model(epochs=50, model_size="n"):
    """训练YOLO模型"""
    model_name = f"yolov8{model_size}.pt"
    model = YOLO(model_name)
    
    results = model.train(
        data="data.yaml",
        epochs=epochs,
        imgsz=640,
        batch=4,
        device="cpu",
        workers=0,
        project="runs/train",
        name=f"yolov8{model_size}_{epochs}ep",
        exist_ok=True,
        patience=10,
        save=True,
        verbose=True,
        lr0=0.01,
        cos_lr=True,
        optimizer="AdamW",
    )
    
    return results

def generate_submission(model_path, conf_threshold=0.15):
    """生成提交文件"""
    from pathlib import Path
    import csv
    
    model = YOLO(model_path)
    test_dir = Path("test/images")
    image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])
    
    with open("submission.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"])
        
        for img_path in image_paths:
            results = model.predict(str(img_path), conf=conf_threshold, iou=0.5, max_det=100, verbose=False)
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        x, y, w, h = box.xywhn[0].tolist()
                        cls = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        writer.writerow([img_path.name, cls, round(x,6), round(y,6), round(w,6), round(h,6), round(conf,6)])

if __name__ == "__main__":
    print("=" * 70)
    print("交通标志检测 - 训练与提交生成")
    print("=" * 70)
    
    # 训练模型
    print("\n[1/2] 训练模型...")
    results = train_model(epochs=50, model_size="n")
    print(f"训练完成! mAP@0.5: {results.box.map:.4f}")
    
    # 生成提交
    print("\n[2/2] 生成提交文件...")
    model_path = "runs/train/yolov8n_50ep/weights/best.pt"
    generate_submission(model_path, conf_threshold=0.15)
    print("提交文件生成完成!")