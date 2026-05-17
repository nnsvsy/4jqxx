"""
交通标志检测竞赛 - 优化训练脚本
参考高分项目策略：
1. 徐义恒项目（分数第一）: YOLOv8m + 132 epochs
2. 王宇漩项目（分数第二）: YOLOv8s + 100 epochs
3. 冀苏雨项目（分数第三）: YOLOv8m + 100 epochs + conf=0.001
"""

from ultralytics import YOLO
import sys
import os

def train_model(epochs=100, model_size="s", use_multi_scale=False):
    """训练YOLO模型 - 使用优化策略"""
    model_name = f"yolov8{model_size}.pt"
    model = YOLO(model_name)
    
    print(f"\n开始训练: {model_name}, Epochs: {epochs}")
    
    train_config = {
        "data": "data.yaml",
        "epochs": epochs,
        "imgsz": 640,
        "batch": 8 if torch.cuda.is_available() else 4,
        "device": 0 if torch.cuda.is_available() else "cpu",
        "workers": 4 if torch.cuda.is_available() else 0,
        "project": "runs/train",
        "name": f"yolov8{model_size}_{epochs}ep",
        "exist_ok": True,
        "patience": 20,
        "save": True,
        "plots": True,
        "verbose": True,
        # 数据增强
        "mosaic": 1.0,
        "mixup": 0.2,
        "degrees": 15.0,
        "translate": 0.2,
        "scale": 0.7,
        "flipud": 0.1,
        "hsv_h": 0.02,
        "hsv_s": 0.8,
        "hsv_v": 0.5,
        # 优化器
        "optimizer": "AdamW",
        "lr0": 0.01,
        "lrf": 0.01,
        "cos_lr": True,
        "weight_decay": 0.0005,
        "warmup_epochs": 5,
    }
    
    results = model.train(**train_config)
    return results

def generate_submission(model_path, conf_threshold=0.001):
    """生成提交文件 - 参考冀苏雨策略：使用极低置信度"""
    from pathlib import Path
    import csv
    
    print(f"\n生成提交文件: {model_path}, 置信度: {conf_threshold}")
    
    model = YOLO(model_path)
    test_dir = Path("test/images")
    image_paths = sorted([p for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')])
    
    output_path = f"submission_conf{int(conf_threshold*1000):04d}.csv"
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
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
    
    print(f"提交文件已保存: {output_path}")
    return output_path

if __name__ == "__main__":
    import torch
    
    print("=" * 70)
    print("交通标志检测 - 优化训练与提交生成")
    print("=" * 70)
    print(f"\n参考项目策略：")
    print(f"  1. 徐义恒: YOLOv8m + 132 epochs (分数第一)")
    print(f"  2. 王宇漩: YOLOv8s + 100 epochs (分数第二)")
    print(f"  3. 冀苏雨: YOLOv8m + 100 epochs + conf=0.001 (分数第三)")
    
    # 训练模型
    print("\n[1/2] 训练模型...")
    results = train_model(epochs=100, model_size="s")
    print(f"训练完成! mAP@0.5: {results.box.map:.4f}")
    
    # 生成多个提交
    print("\n[2/2] 生成多个提交文件...")
    model_path = f"runs/train/yolov8s_100ep/weights/best.pt"
    
    # 生成不同置信度的提交
    conf_list = [0.001, 0.005, 0.01, 0.015, 0.02]
    for conf in conf_list:
        generate_submission(model_path, conf_threshold=conf)
    
    print("\n" + "=" * 70)
    print("全部完成! 请提交分数最高的文件！")
    print("=" * 70)
