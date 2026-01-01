from ultralytics import YOLO
import os
from config import *

def train_yolov8():
    # 1. 加载预训练模型（迁移学习，加速训练且提升精度）
    model = YOLO(MODEL_TYPE)
    
    # 2. 启动训练
    results = model.train(
        data=os.path.join(ROOT_DIR, "dataset.yaml"),  # 数据集配置文件
        epochs=EPOCHS,                                # 训练轮数
        batch=BATCH_SIZE,                             # 批次大小
        imgsz=IMG_SIZE,                               # 图像尺寸
        device="0" if os.path.exists("/dev/nvidia0") else "cpu",  # 自动识别GPU/CPU
        patience=10,                                  # 早停（10轮无提升则停止）
        save=True,                                    # 保存最佳模型
        project=os.path.join(ROOT_DIR, "12-30"),       # 训练结果保存路径
        name="train",                                 # 实验名称
        augment=True,                                 # 开启数据增强（应对姿态/背景变化）
        pretrained=True                               # 使用预训练权重
    )
    
    # 3. 打印训练结果
    print("训练完成！最佳模型路径：", os.path.join(str(results.save_dir), "weights", "best.pt"))

if __name__ == "__main__":
    train_yolov8()