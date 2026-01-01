from ultralytics import YOLO
import os
from config import *

def evaluate_model():
    # 1. 加载训练好的模型
    model = YOLO(BEST_MODEL_PATH)
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"错误：模型文件 {BEST_MODEL_PATH} 不存在！请先训练模型")
        exit(1)
    
    # 2. 评估验证集
    val_results = model.val(
        data=os.path.join(ROOT_DIR, "dataset.yaml"),
        imgsz=IMG_SIZE,
        device="0" if os.path.exists("/dev/nvidia0") else "cpu"
    )
    
    # 3. 评估测试集(pic1/pic2/mixed-color-background-pic3)
    print("\n===== 测试集评估(pic1) =====")
    model.val(
        data=os.path.join(TEST_DATA_DIR, "pic1", "pic1.yaml"),  # 指向测试集yaml
        imgsz=IMG_SIZE,
        device="0" if os.path.exists("/dev/nvidia0") else "cpu"
    )

    print("\n===== 测试集评估(pic2) =====")
    model.val(
        data=os.path.join(TEST_DATA_DIR, "pic2", "pic2.yaml"),  # 指向测试集yaml
        imgsz=IMG_SIZE,
        device="0" if os.path.exists("/dev/nvidia0") else "cpu"
    )
    
    # print("\n===== 测试集评估(mixed-color-background-pic3) =====")
    # model.val(
    #     data=os.path.join(TEST_DATA_DIR, "mixed-color-background-pic3", "mixed-color-background-pic3.yaml"),  # 指向测试集yaml
    #     imgsz=IMG_SIZE,
    #     device="0" if os.path.exists("/dev/nvidia0") else "cpu"
    # )
    
    # 4. 打印核心指标(mAP是检测精度的核心指标)
    print(f"\n验证集mAP@0.5: {val_results.box.map50:.4f}")
    print(f"验证集mAP@0.5:0.95: {val_results.box.map:.4f}")

if __name__ == "__main__":
    evaluate_model()