import os
import shutil
import random
import yaml
from sklearn.model_selection import train_test_split
from config import *  # 确保导入MIXED_RAW_DATA_DIR和MIXED_LABELS_DIR

def create_yolo_dirs():
    """创建YOLO格式数据集目录(原有逻辑不变)"""
    for split in ["train", "val"]:
        img_dir = os.path.join(YOLO_DATA_DIR, split, "images")
        lbl_dir = os.path.join(YOLO_DATA_DIR, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

def collect_image_paths():
    """收集所有带标注的图片路径(包括白色背景和混色背景)"""
    img_paths = []
    
    # 1. 收集白色背景数据(原有逻辑，按类别子文件夹)
    print("===== 收集白色背景数据 =====")
    for cls_name in CLASSES:
        img_cls_dir = os.path.join(RAW_DATA_DIR, cls_name)
        lbl_cls_dir = os.path.join(LABELS_DIR, cls_name)
        if not os.path.exists(img_cls_dir):
            print(f"警告：白色背景图片文件夹 {img_cls_dir} 不存在")
            continue
        if not os.path.exists(lbl_cls_dir):
            print(f"警告：白色背景标注文件夹 {lbl_cls_dir} 不存在")
            continue
        for img_name in os.listdir(img_cls_dir):
            if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(img_cls_dir, img_name)
                lbl_name = os.path.splitext(img_name)[0] + ".txt"
                lbl_path = os.path.join(lbl_cls_dir, lbl_name)
                if os.path.exists(lbl_path):
                    img_paths.append((img_path, lbl_path))
                else:
                    print(f"警告：{img_path} 无对应标注文件 {lbl_path}")
    
    # 2. 新增：收集混色背景数据(单一文件夹)
    print("\n===== 收集混色背景数据 =====")
    if not os.path.exists(MIXED_RAW_DATA_DIR):
        print(f"警告：混色背景图片文件夹 {MIXED_RAW_DATA_DIR} 不存在，跳过")
        return img_paths
    if not os.path.exists(MIXED_LABELS_DIR):
        print(f"警告：混色背景标注文件夹 {MIXED_LABELS_DIR} 不存在，跳过")
        return img_paths
    
    # 遍历混色图片文件夹下所有图片
    for img_name in os.listdir(MIXED_RAW_DATA_DIR):
        if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(MIXED_RAW_DATA_DIR, img_name)
            # 标注文件名为图片名对应的txt
            lbl_name = os.path.splitext(img_name)[0] + ".txt"
            lbl_path = os.path.join(MIXED_LABELS_DIR, lbl_name)
            if os.path.exists(lbl_path):
                img_paths.append((img_path, lbl_path))
            else:
                print(f"警告：{img_path} 无对应标注文件 {lbl_path}")
    
    return img_paths

def split_and_copy_data(img_paths):
    """划分训练/验证集并复制文件(原有逻辑不变)"""
    train_paths, val_paths = train_test_split(
        img_paths, train_size=TRAIN_VAL_SPLIT, random_state=42
    )
    
    # 复制训练集
    for img_path, lbl_path in train_paths:
        dst_img = os.path.join(YOLO_DATA_DIR, "train", "images", os.path.basename(img_path))
        shutil.copy(img_path, dst_img)
        dst_lbl = os.path.join(YOLO_DATA_DIR, "train", "labels", os.path.basename(lbl_path))
        shutil.copy(lbl_path, dst_lbl)
    
    # 复制验证集
    for img_path, lbl_path in val_paths:
        dst_img = os.path.join(YOLO_DATA_DIR, "val", "images", os.path.basename(img_path))
        shutil.copy(img_path, dst_img)
        dst_lbl = os.path.join(YOLO_DATA_DIR, "val", "labels", os.path.basename(lbl_path))
        shutil.copy(lbl_path, dst_lbl)

def create_yolo_yaml():
    """生成YOLO配置文件(原有逻辑不变)"""
    yaml_data = {
        "path": YOLO_DATA_DIR,
        "train": "train/images",
        "val": "val/images",
        "nc": NUM_CLASSES,
        "names": CLASSES
    }
    yaml_path = os.path.join(ROOT_DIR, "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_data, f, indent=2)
    print(f"数据集配置文件已生成：{yaml_path}")

if __name__ == "__main__":
    create_yolo_dirs()
    img_paths = collect_image_paths()
    if not img_paths:
        print("错误：未找到带标注的图片！请先检查标注文件是否存在")
        exit(1)
    split_and_copy_data(img_paths)
    create_yolo_yaml()
    print("数据预处理完成! 白色背景和混色背景数据已合并至yolo_dataset")