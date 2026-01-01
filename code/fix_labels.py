"""
遍历所有标注文件，将其中的类别索引替换为全局索引
"""

import os
from config import CLASSES, LABELS_DIR

def fix_label_indices():
    # 建立类别到全局索引的映射（关键）
    cls_to_idx = {cls: idx for idx, cls in enumerate(CLASSES)}
    
    # 遍历每个类别文件夹（如bottled-water、canned-drinks等）
    for cls_name in CLASSES:
        lbl_dir = os.path.join(LABELS_DIR, cls_name)
        if not os.path.exists(lbl_dir):
            print(f"警告：标注文件夹 {lbl_dir} 不存在，跳过")
            continue
        
        # 处理该类别下的所有标注文件
        for txt_name in os.listdir(lbl_dir):
            if not txt_name.endswith(".txt"):
                continue
            txt_path = os.path.join(lbl_dir, txt_name)
            
            # 读取标注内容并修正索引
            with open(txt_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            
            new_lines = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # YOLO标注格式：[类别索引] [x_center] [y_center] [width] [height]
                parts = line.split()
                if len(parts) != 5:
                    print(f"无效标注：{txt_path} 中的行 '{line}'")
                    continue
                # 替换为全局索引（当前文件夹的类别固定为cls_name，所以直接取全局索引）
                new_line = f"{cls_to_idx[cls_name]} {parts[1]} {parts[2]} {parts[3]} {parts[4]}\n"
                new_lines.append(new_line)
            
            # 写回修正后的标注
            with open(txt_path, "w", encoding="utf-8") as f:
                f.writelines(new_lines)
            print(f"已修正：{txt_path}")

if __name__ == "__main__":
    fix_label_indices()
    print("所有标注文件索引修正完成！")