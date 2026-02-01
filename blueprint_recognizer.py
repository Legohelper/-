#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import cv2
import csv
import numpy as np
from datetime import datetime
from PIL import Image, ImageEnhance, ImageFilter

# ======================
# 设备列表与特征（原作者定义）
# ======================

MACHINE_LIST = [
    "协议核心", "电驱矿机", "II型电驱矿机", "便携源石矿机", "水泵", "精炼炉", "粉碎机", "齿轮机",
    "塑形机", "配件机", "灌装机", "封装机", "采种机", "种植机", "研磨机", "装备原件机",
    "供电桩", "中继器", "协议储存箱", "便捷存取站", "仓库存取线源桩", "仓库存取线基段",
    "仓库取货口", "仓库存货口", "洒水机", "给水器", "滑索架"
]

MACHINE_FEATURES = {
    "协议核心": {"shape": "circle", "color": "light_blue", "size": "medium"},
    "电驱矿机": {"shape": "rectangle", "color": "gray", "size": "large"},
    "II型电驱矿机": {"shape": "rectangle", "color": "dark_gray", "size": "xlarge"},
    "便携源石矿机": {"shape": "square", "color": "light_gray", "size": "small"},
    "水泵": {"shape": "cylinder", "color": "blue", "size": "medium"},
    "精炼炉": {"shape": "rectangle", "color": "red", "size": "large"},
    "粉碎机": {"shape": "cube", "color": "black", "size": "large"},
    "齿轮机": {"shape": "circle", "color": "silver", "size": "medium"},
    "塑形机": {"shape": "rectangle", "color": "yellow", "size": "large"},
    "配件机": {"shape": "rectangle", "color": "green", "size": "large"},
    "灌装机": {"shape": "cylinder", "color": "white", "size": "large"},
    "封装机": {"shape": "rectangle", "color": "purple", "size": "large"},
    "采种机": {"shape": "square", "color": "light_green", "size": "small"},
    "种植机": {"shape": "rectangle", "color": "green", "size": "large"},
    "研磨机": {"shape": "circle", "color": "green", "size": "medium"},
    "装备原件机": {"shape": "rectangle", "color": "blue", "size": "large"},
    "供电桩": {"shape": "cylinder", "color": "yellow", "size": "xlarge"},
    "中继器": {"shape": "square", "color": "light_blue", "size": "small"},
    "协议储存箱": {"shape": "rectangle", "color": "gray", "size": "large"},
    "便捷存取站": {"shape": "rectangle", "color": "white", "size": "xlarge"},
    "仓库存取线源桩": {"shape": "cylinder", "color": "gray", "size": "medium"},
    "仓库存取线基段": {"shape": "rectangle", "color": "gray", "size": "xlarge"},
    "仓库取货口": {"shape": "rectangle", "color": "white", "size": "large"},
    "仓库存货口": {"shape": "rectangle", "color": "white", "size": "large"},
    "洒水机": {"shape": "circle", "color": "light_blue", "size": "medium"},
    "给水器": {"shape": "cylinder", "color": "blue", "size": "medium"},
    "滑索架": {"shape": "triangle", "color": "gray", "size": "large"}
}

# ======================
# 原作者自动识别函数
# ======================

def preprocess_image(img_path):
    try:
        img = Image.open(img_path).convert("RGB")
        img = img.filter(ImageFilter.MedianFilter(size=3))
        img = ImageEnhance.Contrast(img).enhance(2.0)
        img = ImageEnhance.Sharpness(img).enhance(2.5)
        return np.array(img)
    except Exception:
        return cv2.imread(img_path)

def detect_shape(contour):
    approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
    if len(approx) == 3:
        return "triangle"
    elif len(approx) == 4:
        (x, y, w, h) = cv2.boundingRect(approx)
        ar = w / float(h)
        return "square" if 0.95 <= ar <= 1.05 else "rectangle"
    elif len(approx) > 4:
        area = cv2.contourArea(contour)
        (x, y), radius = cv2.minEnclosingCircle(contour)
        circle_area = np.pi * (radius ** 2)
        return "circle" if area / circle_area > 0.85 else "cylinder"
    return "unknown"

def detect_color(hsv, x, y):
    h, s, v = hsv[y, x]
    if h < 10 or h > 170: return "red"
    elif 10 <= h < 30: return "yellow"
    elif 30 <= h < 70: return "green"
    elif 70 <= h < 100: return "light_green"
    elif 100 <= h < 130: return "blue"
    elif 130 <= h < 150: return "light_blue"
    elif 150 <= h < 170: return "purple"
    elif s < 30: return "white"
    elif v < 30: return "black"
    else: return "gray"

def local_recognize_enhanced(img_path):
    img = preprocess_image(img_path)
    if img is None:
        return [{"type": MACHINE_LIST[i], "x": 100+i*20, "y": 200+i*20} for i in range(10)]
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    machines = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200 or area > 10000:
            continue
        shape = detect_shape(cnt)
        (x, y, w, h) = cv2.boundingRect(cnt)
        center_x = x + w // 2
        center_y = y + h // 2
        color = detect_color(hsv, center_x, center_y)
        size = "small" if max(w, h) < 50 else "medium" if max(w, h) < 100 else "large" if max(w, h) < 150 else "xlarge"
        
        matched = None
        for machine, feat in MACHINE_FEATURES.items():
            if feat["shape"] == shape and feat["color"] == color and feat["size"] == size:
                matched = machine
                break
        if matched:
            machines.append({"type": matched, "x": center_x, "y": center_y})
    
    remaining = 10 - len(machines)
    for i in range(remaining):
        machines.append({"type": MACHINE_LIST[(len(machines)+i) % len(MACHINE_LIST)], "x": 100+(len(machines)+i)*20, "y": 200+(len(machines)+i)*20})
    
    return machines

# ======================
# 模板匹配识别模块（新增）
# ======================

def nms_boxes(boxes, scores, iou_threshold=0.3):
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep

def template_based_recognize(img_path, template_dir="templates", score_thresh=0.75):
    if not os.path.exists(template_dir):
        print(f"⚠️ 模板目录 {template_dir} 不存在，跳过模板识别")
        return []
    
    img = cv2.imread(img_path)
    if img is None:
        return []
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detections = []
    
    for device_name in MACHINE_LIST:
        template_path = os.path.join(template_dir, f"{device_name}.png")
        if not os.path.isfile(template_path):
            continue
        
        templ = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
        if templ is None or templ.size == 0:
            continue
        
        scales = np.linspace(0.8, 1.2, 9)
        all_boxes = []
        all_scores = []
        
        for scale in scales:
            h, w = templ.shape[:2]
            new_w, new_h = int(w * scale), int(h * scale)
            if new_w < 5 or new_h < 5:
                continue
            resized_templ = cv2.resize(templ, (new_w, new_h))
            
            if resized_templ.shape[0] > gray_img.shape[0] or resized_templ.shape[1] > gray_img.shape[1]:
                continue
                
            res = cv2.matchTemplate(gray_img, resized_templ, cv2.TM_CCOEFF_NORMED)
            loc = np.where(res >= score_thresh)
            
            for pt in zip(*loc[::-1]):
                x1, y1 = pt
                x2, y2 = x1 + new_w, y1 + new_h
                all_boxes.append([x1, y1, x2, y2])
                all_scores.append(res[y1, x1])
        
        if all_boxes:
            boxes = np.array(all_boxes, dtype=np.float32)
            scores = np.array(all_scores)
            keep_indices = nms_boxes(boxes, scores, iou_threshold=0.3)
            for idx in keep_indices:
                x1, y1, x2, y2 = boxes[idx].astype(int)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                detections.append({"type": device_name, "x": cx, "y": cy})
    
    return detections

def merge_detections(dets1, dets2, distance_thresh=30):
    all_dets = dets2 + dets1  # 模板结果优先保留
    if not all_dets:
        return []
    merged = []
    used = [False] * len(all_dets)
    for i, det_a in enumerate(all_dets):
        if used[i]:
            continue
        merged.append(det_a)
        used[i] = True
        for j in range(i+1, len(all_dets)):
            if used[j]:
                continue
            dist = np.hypot(det_a['x'] - all_dets[j]['x'], det_a['y'] - all_dets[j]['y'])
            if dist < distance_thresh:
                used[j] = True
    return merged

def is_synthetic_data(x, y, tolerance=5):
    if 100 <= x <= 500 and 200 <= y <= 600:
        i_x = (x - 100) / 20
        i_y = (y - 200) / 20
        if abs(i_x - round(i_x)) < tolerance and abs(i_y - round(i_y)) < tolerance and abs(i_x - i_y) < tolerance:
            return True
    return False

# ======================
# CSV 映射表
# ======================

MACHINE_TO_CSV = {
    "协议核心": ["IC-QFP100", "IC", "", 100, 200],
    "电驱矿机": ["R0402J-100Ω", "RES", "100Ω", 110, 210],
    "II型电驱矿机": ["R0402J-200Ω", "RES", "200Ω", 120, 220],
    "便携源石矿机": ["R0201J-100Ω", "RES", "100Ω", 130, 230],
    "水泵": ["CONN-WATER-4P", "CONN", "", 140, 240],
    "精炼炉": ["LED-0603-R", "LED", "R", 150, 250],
    "粉碎机": ["LED-0603-B", "LED", "B", 160, 260],
    "齿轮机": ["GEAR-0603", "GEAR", "", 170, 270],
    "塑形机": ["IC-SOP8", "IC", "", 180, 280],
    "配件机": ["IC-SOP16", "IC", "", 190, 290],
    "灌装机": ["CONN-3IN2OUT", "CONN", "", 200, 300],
    "封装机": ["FUSE-0603-2A", "FUSE", "2A", 210, 310],
    "采种机": ["SENSOR-PLANT", "SENSOR", "", 220, 320],
    "种植机": ["SENSOR-LIGHT", "SENSOR", "", 230, 330],
    "研磨机": ["LED-0603-G", "LED", "G", 240, 340],
    "装备原件机": ["SW-PUSH-6x6", "SW", "", 250, 350],
    "供电桩": ["CONN-MICROUSB", "CONN", "", 260, 360],
    "中继器": ["IND-0603-10uH", "IND", "10uH", 270, 370],
    "协议储存箱": ["CAP-ARRAY-4P", "CAP", "", 280, 380],
    "便捷存取站": ["RES-ARRAY-8P", "RES", "", 290, 390],
    "仓库存取线源桩": ["CAP-ARRAY-8P", "CAP", "", 300, 400],
    "仓库存取线基段": ["RES-ARRAY-4P", "RES", "", 310, 410],
    "仓库取货口": ["CONN-1IN1OUT", "CONN", "", 320, 420],
    "仓库存货口": ["CONN-1IN1OUT", "CONN", "", 330, 430],
    "洒水机": ["SENSOR-HUMIDITY", "SENSOR", "", 340, 440],
    "给水器": ["VALVE-WATER-1P", "VALVE", "", 350, 450],
    "滑索架": ["CONN-CABLE-1P", "CONN", "", 360, 460]
}

# ======================
# 手动标注系统
# ======================

class BlueprintAnnotator:
    def __init__(self, img_path, initial_detections=None):
        self.img_path = img_path
        self.original_img = cv2.imread(img_path)
        if self.original_img is None:
            raise ValueError(f"无法加载图像: {img_path}")
        
        self.detections = []
        if initial_detections:
            for det in initial_detections:
                base_size = 60
                if det["type"] in MACHINE_FEATURES:
                    sz = MACHINE_FEATURES[det["type"]]["size"]
                    size_map = {"small": 30, "medium": 60, "large": 90, "xlarge": 120}
                    base_size = size_map.get(sz, 60)
                half = base_size // 2
                self.detections.append({
                    'type': det['type'],
                    'x': det['x'],
                    'y': det['y'],
                    'bbox': [det['x'] - half, det['y'] - half, det['x'] + half, det['y'] + half]
                })
        
        self.current_device = MACHINE_LIST[0]
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.scale_factor = 1.0
        
        h, w = self.original_img.shape[:2]
        max_w, max_h = 1200, 800
        if w > max_w or h > max_h:
            scale_w = max_w / w
            scale_h = max_h / h
            self.scale_factor = min(scale_w, scale_h)
            display_w = int(w * self.scale_factor)
            display_h = int(h * self.scale_factor)
            self.display_img = cv2.resize(self.original_img, (display_w, display_h))
        else:
            self.display_img = self.original_img.copy()
    
    def show_device_menu(self):
        print("\n=== 选择设备类型 ===")
        for i, device in enumerate(MACHINE_LIST, 1):
            print(f"{i:2d}. {device}")
        print("====================")
        while True:
            try:
                choice = input("请输入设备编号（或按回车取消）: ").strip()
                if not choice:
                    return
                idx = int(choice) - 1
                if 0 <= idx < len(MACHINE_LIST):
                    self.current_device = MACHINE_LIST[idx]
                    print(f"已切换到: {self.current_device}")
                    return
                else:
                    print("编号超出范围，请重试")
            except ValueError:
                print("请输入有效数字")
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end_point = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            
            x1_display, y1_display = self.start_point
            x2_display, y2_display = self.end_point
            
            x1_orig = int(min(x1_display, x2_display) / self.scale_factor)
            y1_orig = int(min(y1_display, y2_display) / self.scale_factor)
            x2_orig = int(max(x1_display, x2_display) / self.scale_factor)
            y2_orig = int(max(y1_display, y2_display) / self.scale_factor)
            
            center_x = (x1_orig + x2_orig) // 2
            center_y = (y1_orig + y2_orig) // 2
            
            self.detections.append({
                'type': self.current_device,
                'x': center_x,
                'y': center_y,
                'bbox': [x1_orig, y1_orig, x2_orig, y2_orig]
            })
    
    def handle_key_input(self, key):
        key = key & 0xFF
        if key == ord('s'):
            return 'save'
        elif key == ord('d') and self.detections:
            self.detections.pop()
        elif key == ord('c'):
            self.detections.clear()
        elif key == ord('t'):
            self.show_device_menu()
        elif key == ord('q'):
            return 'quit'
        return 'continue'
    
    def run_annotation(self):
        window_name = f"Blueprint Annotator - {os.path.basename(self.img_path)}"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self.mouse_callback)
        
        print("操作说明:")
        print("- 拖拽鼠标框选设备")
        print("- 按 't' 在终端选择具体设备类型")
        print("- 按 's' 保存并退出")
        print("- 按 'd' 删除最后一个标注")
        print("- 按 'c' 清空所有标注")
        print("- 按 'q' 退出不保存")
        
        while True:
            display_frame = self.display_img.copy()
            
            if self.drawing and self.start_point and self.end_point:
                cv2.rectangle(display_frame, self.start_point, self.end_point, (255, 0, 0), 2)
            
            for i, det in enumerate(self.detections):
                x1_disp = int(det['bbox'][0] * self.scale_factor)
                y1_disp = int(det['bbox'][1] * self.scale_factor)
                x2_disp = int(det['bbox'][2] * self.scale_factor)
                y2_disp = int(det['bbox'][3] * self.scale_factor)
                color = (0, 255, 0)
                cv2.rectangle(display_frame, (x1_disp, y1_disp), (x2_disp, y2_disp), color, 2)
                label = f"{i+1}:{det['type'][:6]}"
                cv2.putText(display_frame, label, (x1_disp, y1_disp - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            cv2.putText(display_frame, f"当前: {self.current_device}", 
                       (10, display_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 255, 255), 2)
            
            cv2.imshow(window_name, display_frame)
            key = cv2.waitKey(1)
            action = self.handle_key_input(key)
            if action == 'save':
                break
            elif action == 'quit':
                self.detections = []
                break
        
        cv2.destroyAllWindows()
        return [{'type': d['type'], 'x': d['x'], 'y': d['y']} for d in self.detections]

# ======================
# CSV 生成
# ======================

def gen_csv(detections, csv_path):
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["序号", "元器件名称", "封装", "值", "PCB_X坐标(mm)", "PCB_Y坐标(mm)", "游戏机器类型"])
        for idx, det in enumerate(detections, 1):
            comp_info = MACHINE_TO_CSV.get(det["type"], ["RES-0603", "RES", "100Ω", 0, 0])
            x_mm = round(det["x"] / 10.0, 2)
            y_mm = round(det["y"] / 10.0, 2)
            writer.writerow([
                idx, comp_info[0], comp_info[1], comp_info[2],
                x_mm, y_mm, det["type"]
            ])

# ======================
# 主程序
# ======================

def main():
    if len(sys.argv) < 3:
        print("用法: python blueprint_annotator.py <输入目录> <输出目录>")
        return
    
    input_dir = sys.argv[1]
    output_dir = sys.argv[2]
    os.makedirs(output_dir, exist_ok=True)
    
    extensions = ['.png', '.jpg', '.jpeg', '.bmp']
    files_to_process = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if any(f.lower().endswith(ext) for ext in extensions)
    ]
    
    if not files_to_process:
        print("未找到图像文件")
        return

    # 模式选择
    while True:
        print("\n请选择识别模式:")
        print("1. 手动标注")
        print("2. 原作者算法（形状+颜色）")
        print("3. 模板匹配（需 templates/ 目录）")
        print("4. 融合模式（原作者 + 模板匹配）")
        mode = input("请输入 (1/2/3/4): ").strip()
        if mode in ('1', '2', '3', '4'):
            break
        else:
            print("请输入 1、2、3 或 4")

    auto_mode = (mode != '1')
    use_original = mode in ('2', '4')
    use_template = mode in ('3', '4')

    for file_path in files_to_process:
        try:
            print(f"\n处理: {os.path.basename(file_path)}")
            initial_dets = []

            if auto_mode:
                all_dets_from_original = []
                all_dets_from_template = []

                if use_original:
                    print("  → 运行原作者算法...")
                    raw1 = local_recognize_enhanced(file_path)
                    real1 = [d for d in raw1 if not is_synthetic_data(d['x'], d['y'])]
                    all_dets_from_original = real1 if real1 else raw1
                    print(f"    识别到 {len(all_dets_from_original)} 个")

                if use_template:
                    print("  → 运行模板匹配...")
                    all_dets_from_template = template_based_recognize(file_path, template_dir="templates")
                    print(f"    识别到 {len(all_dets_from_template)} 个")

                if use_original and use_template:
                    print("  → 融合并去重...")
                    initial_dets = merge_detections(all_dets_from_original, all_dets_from_template, distance_thresh=30)
                    print(f"    融合后共 {len(initial_dets)} 个")
                else:
                    initial_dets = all_dets_from_original + all_dets_from_template

                confirm = input("是否在此基础上手动修正？(y/n，默认 y): ").strip().lower()
                if confirm == 'n':
                    filename = os.path.splitext(os.path.basename(file_path))[0]
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    output_path = os.path.join(output_dir, f"终末地_EDA_result_{filename}_{timestamp}.csv")
                    gen_csv(initial_dets, output_path)
                    print(f"自动结果已保存: {output_path}")
                    continue

            annotator = BlueprintAnnotator(file_path, initial_detections=initial_dets)
            final_detections = annotator.run_annotation()

            if not final_detections:
                continue

            filename = os.path.splitext(os.path.basename(file_path))[0]
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = os.path.join(output_dir, f"终末地_EDA_result_{filename}_{timestamp}.csv")
            gen_csv(final_detections, output_path)
            print(f"完成: {os.path.basename(file_path)} -> {len(final_detections)} 个设备")

        except Exception as e:
            import traceback
            print(f"失败: {file_path} - {e}")
            traceback.print_exc()

if __name__ == "__main__":
    main()
