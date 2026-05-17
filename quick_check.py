"""
快速验证脚本 - 检查环境是否正常
"""

print("检查Python环境...")
import sys
print(f"Python: {sys.version}")

print("\n检查PyTorch...")
try:
    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
except:
    print("PyTorch未安装或有问题")

print("\n检查YOLO...")
try:
    from ultralytics import YOLO
    print("Ultralytics导入成功")

    print("\n尝试加载模型...")
    model = YOLO("yolov8n.pt")
    print("模型加载成功")

    print("\n尝试预测...")
    from pathlib import Path
    test_images = list(Path("test/images").glob("*.jpg"))[:1]
    if test_images:
        results = model.predict(str(test_images[0]), verbose=False)
        print(f"预测成功! 检测到 {len(results[0].boxes) if results[0].boxes is not None else 0} 个目标")

    print("\n✓ 环境检查完成!")
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()