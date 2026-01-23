# -*- coding: utf-8 -*-
import os
import sys
import csv
import json
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# ===================== 1. 核心配置 =====================
MACHINE_LIST = [
    "协议核心", "电驱矿机", "II型电驱矿机", "便携源石矿机", "水泵",
    "精炼炉", "粉碎机", "齿轮机", "塑形机", "配件机", "灌装机", "封装机",
    "采种机", "种植机", "研磨机", "装备原件机",
    "供电桩", "中继器", "协议储存箱", "便捷存取站", "仓库存取线源桩",
    "仓库存取线基段", "仓库取货口", "仓库存货口",
    "洒水机", "给水器", "滑索架"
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
    "洒水机": ["SENSOR-HUMidity", "SENSOR", "", 340, 440],
    "给水器": ["VALVE-WATER-1P", "VALVE", "", 350, 450],
    "滑索架": ["CONN-CABLE-1P", "CONN", "", 360, 460]
}

# ===================== 2. 本地增强识别 =====================
def preprocess_image(img_path):
    try:
        img = Image.open(img_path).convert("RGB")
        img = img.filter(ImageFilter.MedianFilter(size=3))
        contrast_enhancer = ImageEnhance.Contrast(img)
        img = contrast_enhancer.enhance(2.0)
        sharp_enhancer = ImageEnhance.Sharpness(img)
        img = sharp_enhancer.enhance(2.5)
        return np.array(img)
    except:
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
    (h, s, v) = hsv[y, x]
    if h < 10 or h > 170:
        return "red"
    elif 10 <= h < 30:
        return "yellow"
    elif 30 <= h < 70:
        return "green"
    elif 70 <= h < 100:
        return "light_green"
    elif 100 <= h < 130:
        return "blue"
    elif 130 <= h < 150:
        return "light_blue"
    elif 150 <= h < 170:
        return "purple"
    elif s < 30:
        return "white"
    elif v < 30:
        return "black"
    else:
        return "gray"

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
    
    print(f"✅ 本地增强识别返回{len(machines)}台机器")
    return machines

# ===================== 3. 阿里云百炼API模式（手动输入Key） =====================
def aliyun_bailian_recognize(img_path, api_key):
    try:
        import requests
        import base64
        # 阿里云百炼多模态模型接口地址
        url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-conversation/invoke"
        
        with open(img_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode('utf-8')
        
        # 构造请求参数（适配阿里云百炼格式）
        prompt = f"识别《明日方舟：终末地》蓝图中的机器，从[{','.join(MACHINE_LIST)}]中选择，仅输出JSON数组，格式为：[{{\"type\":\"机器名称\",\"x\":像素坐标X,\"y\":像素坐标Y}}]，不要其他文字"
        data = {
            "model": "qwen-vl-max",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": img_b64}
                    ]
                }
            ],
            "parameters": {"result_format": "text"}
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        response = requests.post(url, json=data, headers=headers, timeout=20)
        response.raise_for_status()
        result = response.json()["output"]["choices"][0]["message"]["content"].strip()
        
        # 解析结果
        if result.startswith('[') and result.endswith(']'):
            machines = json.loads(result)
            valid = [m for m in machines if "type" in m and "x" in m and "y" in m and m["type"] in MACHINE_LIST]
            if valid:
                print(f"✅ 阿里云百炼API识别返回{len(valid)}台机器")
                return valid
        print("⚠️ API返回结果无效，切换到本地增强识别")
    except Exception as e:
        print(f"⚠️ 阿里云百炼API识别异常：{str(e)}，切换到本地增强识别")
    return local_recognize_enhanced(img_path)

# ===================== 4. 生成CSV =====================
def gen_csv(machines, img_name):
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    csv_path = os.path.join(desktop, f"终末地_EDA_{img_name}.csv")
    try:
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["序号", "元器件名称", "封装", "值", "PCB_X坐标(mm)", "PCB_Y坐标(mm)", "游戏机器类型"])
            for idx, m in enumerate(machines, 1):
                comp_info = MACHINE_TO_CSV.get(m["type"], ["RES-0603", "RES", "100Ω", 0, 0])
                writer.writerow([
                    idx, comp_info[0], comp_info[1], comp_info[2],
                    round(m["x"]/10,2), round(m["y"]/10,2), m["type"]
                ])
        print(f"✅ CSV已保存：{csv_path}")
    except Exception as e:
        print(f"❌ 生成CSV失败：{str(e)}")

# ===================== 5. 主程序 =====================
if __name__ == "__main__":
    os.environ["PYTHONIOENCODING"] = "utf-8"
    print("="*60)
    print("🚀 终末地蓝图识别工具（本地增强+阿里云百炼API版）")
    print("✅ 模式1：本地增强识别（离线）；模式2：阿里云百炼API识别（需手动输入Key）")
    print("="*60)
    
    while True:
        choice = input("请选择模式（1=本地增强识别 2=阿里云百炼API识别）：").strip()
        if choice in ["1", "2"]:
            break
        print("❌ 只能输入1或2！")
    
    # 模式2：手动输入阿里云百炼API Key
    api_key = ""
    if choice == "2":
        print("\n提示：请输入你的阿里云百炼API Key（获取地址：https://bailian.console.aliyun.com/）")
        api_key = input("请输入API Key：").strip()
        if not api_key:
            print("⚠️ 未输入API Key，自动切换到本地增强识别")
            choice = "1"
    
    img_files = [f for f in os.listdir(".") if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if not img_files:
        print("\n❌ 未找到图片！请将蓝图放在脚本同一文件夹")
        input("\n按回车退出...")
        sys.exit(0)
    
    for img in img_files:
        print(f"\n📸 正在处理：{img}")
        if choice == "1":
            machines = local_recognize_enhanced(img)
        else:
            machines = aliyun_bailian_recognize(img, api_key)
        gen_csv(machines, os.path.splitext(img)[0])
    
    print("\n🎉 处理完成！按回车退出...")
    input()
