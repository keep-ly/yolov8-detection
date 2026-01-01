import cv2
import os
import random
from ultralytics import YOLO
from config import *

# 为每个类别定义不同颜色（BGR格式）
# 若CLASSES已在config中定义，这里会自动适配其类别
CLASS_COLORS = {}
if 'CLASSES' in globals():
    # 为每个类别生成随机颜色（确保不同类别颜色不同）
    random.seed(42)  # 固定随机种子，保证颜色一致性
    for cls in CLASSES:
        CLASS_COLORS[cls] = (random.randint(50, 200), random.randint(50, 200), random.randint(50, 200))
else:
    # 默认颜色（若未定义CLASSES）
    CLASS_COLORS = {"default": (0, 255, 0)}

def crop_target_area(img):
    """裁剪目标台区域，减少背景干扰"""
    x1, y1, x2, y2 = TARGET_AREA
    # 防止坐标越界
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img.shape[1], x2)
    y2 = min(img.shape[0], y2)
    return img[y1:y2, x1:x2], (x1, y1)

def infer_image(img_path, save_dir="infer_results"):
    """单张图片推理"""
    # 1. 加载模型
    model = YOLO(BEST_MODEL_PATH)
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"错误：模型文件 {BEST_MODEL_PATH} 不存在！")
        return
    
    # 2. 读取图片并裁剪目标台
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误：无法读取图片 {img_path}")
        return
    crop_img, (x_offset, y_offset) = crop_target_area(img)
    
    # 3. 推理
    results = model(crop_img, imgsz=IMG_SIZE, conf=0.5)  # conf=0.5：置信度阈值
    
    # 4. 绘制检测框（还原到原始图片坐标）
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # 获取框坐标（裁剪后的）
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            # 还原到原始图片坐标
            x1 += x_offset
            y1 += y_offset
            x2 += x_offset
            y2 += y_offset
            # 类别和置信度
            cls_id = int(box.cls[0])
            cls_name = CLASSES[cls_id] if 'CLASSES' in globals() else f"class_{cls_id}"
            conf = float(box.conf[0])
            
            # 获取该类别的颜色
            color = CLASS_COLORS.get(cls_name, (0, 255, 0))  # 默认绿色
            # 绘制框（线宽调整为1）
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness=1)
            # 绘制文字（线宽调整为1）
            cv2.putText(
                img, f"{cls_name} {conf:.2f}", 
                (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness=1
            )
    
    # 5. 保存结果
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, os.path.basename(img_path))
    cv2.imwrite(save_path, img)
    print(f"推理结果已保存：{save_path}")
    # 显示结果（可选）
    cv2.imshow("Inference Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def infer_video(video_path=0):
    """视频/摄像头推理（适配第二轮旋转目标）"""
    # 1. 加载模型
    model = YOLO(BEST_MODEL_PATH)
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"错误：模型文件 {BEST_MODEL_PATH} 不存在！")
        return
    
    # 2. 打开视频/摄像头
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误：无法打开视频/摄像头 {video_path}")
        return
    
    # 3. 实时推理
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # 裁剪目标台区域
        crop_frame, (x_offset, y_offset) = crop_target_area(frame)
        
        # 推理（实时检测）
        results = model(crop_frame, imgsz=IMG_SIZE, conf=0.5, verbose=False)
        
        # 绘制检测框
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                x1 += x_offset
                y1 += y_offset
                x2 += x_offset
                y2 += y_offset
                cls_id = int(box.cls[0])
                cls_name = CLASSES[cls_id] if 'CLASSES' in globals() else f"class_{cls_id}"
                conf = float(box.conf[0])
                
                # 获取该类别的颜色
                color = CLASS_COLORS.get(cls_name, (0, 255, 0))  # 默认绿色
                # 绘制框（线宽调整为1）
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=1)
                # 绘制文字（线宽调整为1）
                cv2.putText(
                    frame, f"{cls_name} {conf:.2f}", 
                    (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness=1
                )
        
        # 显示画面
        cv2.imshow("Real-time Detection", frame)
        # 按q退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 示例1：单张图片推理（替换为你的测试图片路径）
    infer_image(os.path.join(TEST_DATA_DIR, "pictures", "mixed-color-background", "017751_0000_707090_1715949938274_Color_640x480.png"))

    # # 示例2：摄像头实时推理（适配第二轮旋转目标）
    # infer_video(video_path=0)  # 0为默认摄像头，也可替换为视频文件路径