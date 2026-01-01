import os


# ===================== 路径配置 =====================
# 项目根路径
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 原始数据集路径
RAW_DATA_DIR = os.path.join(ROOT_DIR, "picture-data", "pictures")

# 标注文件路径
LABELS_DIR = os.path.join(ROOT_DIR, "Labels", "White-background")

# 混色背景标注文件路径
MIXED_LABELS_DIR = os.path.join(ROOT_DIR, "Labels", "Mixed-color-background")

# 混色背景原始图片路径
MIXED_RAW_DATA_DIR = os.path.join(RAW_DATA_DIR, "mixed-color-background")

# 处理后的YOLO格式数据集路径
YOLO_DATA_DIR = os.path.join(ROOT_DIR, "yolo_dataset")

# 测试集路径
TEST_DATA_DIR = os.path.join(ROOT_DIR, "picture-data")


# ===================== 类别配置 =====================
# 类别名称（按顺序对应class_id：0-4）
CLASSES = [
    "bottled-water",   # 瓶装水
    "canned-drinks",   # 罐装饮料
    "chips",           # 薯片
    "corn",            # 玉米
    "hanger"           # 衣架
]
# 类别数
NUM_CLASSES = len(CLASSES)


# ===================== 训练配置 =====================
# YOLO模型类型（n/s/m/l/x，n最轻最快，x最准最慢，推荐s）
MODEL_TYPE = os.path.join(ROOT_DIR, "yolov8s.pt")

# 训练轮数
EPOCHS = 30

# 批次大小（根据你的显卡显存调整，8/16/32）
BATCH_SIZE = 4

# 图像尺寸（固定摄像头拍摄，推荐640，匹配YOLO默认）
IMG_SIZE = 640

# 训练集/验证集划分比例
TRAIN_VAL_SPLIT = 0.8  # 80%训练，20%验证


# ===================== 推理配置 =====================
# 训练好的模型路径（训练后生成）
BEST_MODEL_PATH = os.path.join(ROOT_DIR, "12-30", "train2", "weights", "best.pt")

# 目标台裁剪区域（根据实际画面调整，减少背景干扰）
# 格式：[x1, y1, x2, y2]（左上角到右下角坐标）
TARGET_AREA = [80, 120, 540, 400]