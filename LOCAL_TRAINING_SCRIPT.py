"""
交通标志检测 - 本地完整训练脚本
请在本地完整环境中运行此脚本
"""

from ultralytics import YOLO

print("=" * 70)
print("交通标志检测 - 完整训练流程")
print("=" * 70)

# 1. 加载预训练模型
print("\n[1/5] 加载YOLOv8s模型...")
model = YOLO("yolov8s.pt")  # 使用更大的模型

# 2. 训练配置
print("\n[2/5] 配置训练参数...")
train_config = {
    "data": "data.yaml",
    "epochs": 100,           # 完整训练100轮
    "imgsz": 640,
    "batch": 8,              # 如果显存不够可以降低到4
    "device": 0,             # 使用GPU: 0表示第一个GPU
    "workers": 8,
    "project": "traffic_sign_model",
    "name": "yolov8s_100ep",
    "exist_ok": True,
    "patience": 20,          # 早停耐心值
    "save": True,
    "plots": True,
    "verbose": True,
    # 数据增强
    "mosaic": 1.0,
    "mixup": 0.2,
    "cutmix": 0.1,
    "degrees": 15.0,
    "translate": 0.2,
    "scale": 0.7,
    "shear": 5.0,
    "fliplr": 0.5,
    "flipud": 0.2,
    "hsv_h": 0.02,
    "hsv_s": 0.8,
    "hsv_v": 0.5,
    # 优化器
    "lr0": 0.01,
    "lrf": 0.01,
    "weight_decay": 0.0005,
    "warmup_epochs": 5.0,
    "cos_lr": True,
    "optimizer": "AdamW",
}

# 3. 开始训练
print("\n[3/5] 开始训练 (100 epochs)...")
print("这可能需要几个小时，请耐心等待...")
results = model.train(**train_config)

# 4. 验证结果
print("\n[4/5] 验证模型性能...")
val_results = model.val()
print(f"mAP@0.5: {val_results.box.map:.4f}")
print(f"mAP50-95: {val_results.box.map50_95:.4f}")
print(f"Precision: {val_results.box.p:.4f}")
print(f"Recall: {val_results.box.r:.4f}")

# 5. 生成最佳提交
print("\n[5/5] 生成最优提交文件...")
from pathlib import Path
import csv

test_dir = Path("test/images")
image_paths = sorted([p for p in test_dir.iterdir() if p.is_file()])

# 找到最优置信度阈值
best_conf = 0.15
best_map = 0

for conf in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
    val_res = model.val(conf=conf, verbose=False)
    if val_res.box.map > best_map:
        best_map = val_res.box.map
        best_conf = conf

print(f"最优置信度阈值: {best_conf} (mAP@0.5: {best_map:.4f})")

# 生成提交
with open("submission.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"])

    for img_path in image_paths:
        results = model.predict(str(img_path), conf=best_conf, iou=0.5, max_det=100, verbose=False)
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x, y, w, h = box.xywhn[0].tolist()
                    cls = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    writer.writerow([img_path.name, cls, round(x,6), round(y,6), round(w,6), round(h,6), round(conf,6)])

print("\n" + "=" * 70)
print("训练和提交文件生成完成!")
print("=" * 70)
print(f"模型保存位置: traffic_sign_model/yolov8s_100ep/weights/best.pt")
print(f"提交文件: submission.csv")