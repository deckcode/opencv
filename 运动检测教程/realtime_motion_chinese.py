"""
实时摄像头运动检测（中文版）
============================

使用PIL绘制中文文本，避免乱码问题

操作说明：
    - 按 'q' 或 'ESC': 退出程序
    - 按 '1-4': 切换检测方法
    - 按 '+/-': 调整灵敏度
    - 按 's': 保存截图
    - 按 'r': 重置背景
    - 按 'h': 显示/隐藏帮助

作者：OpenCV教学示例
"""

import cv2
import numpy as np
from datetime import datetime
import os
from PIL import Image, ImageDraw, ImageFont
import platform


class ChineseMotionDetector:
    """支持中文显示的运动检测器"""
    
    def __init__(self):
        self.method = 'mog2'
        self.threshold = 30
        self.min_area = 500
        
        # 背景减除器
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
        
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.motion_count = 0
        self.frame_count = 0
        
        # 加载中文字体
        self.setup_font()
    
    def setup_font(self):
        """设置中文字体"""
        system = platform.system()
        try:
            if system == 'Darwin':  # macOS
                font_path = '/System/Library/Fonts/PingFang.ttc'
            elif system == 'Windows':
                font_path = 'C:/Windows/Fonts/msyh.ttc'
            else:  # Linux
                font_path = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
            
            self.font_small = ImageFont.truetype(font_path, 16)
            self.font_medium = ImageFont.truetype(font_path, 20)
        except Exception as e:
            print(f"警告: 无法加载中文字体 ({e})")
            self.font_small = ImageFont.load_default()
            self.font_medium = ImageFont.load_default()
    
    def put_chinese_text(self, img, text, position, font, color=(0, 255, 0)):
        """在图像上绘制中文文本"""
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        color_rgb = (color[2], color[1], color[0])
        draw.text(position, text, font=font, fill=color_rgb)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    def detect_motion(self, frame):
        """检测运动"""
        fg_mask = self.bg_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)
        return fg_mask
    
    def find_objects(self, mask):
        """查找运动物体"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        objects = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_area:
                x, y, w, h = cv2.boundingRect(contour)
                objects.append({'bbox': (x, y, w, h), 'area': area})
        return objects
    
    def draw_results(self, frame, objects):
        """绘制检测结果"""
        result = frame.copy()
        
        # 绘制运动物体
        for i, obj in enumerate(objects):
            x, y, w, h = obj['bbox']
            cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # 使用中文标签
            label = f"运动物体 {i+1}"
            result = self.put_chinese_text(result, label, (x+5, y-25), 
                                          self.font_small, (0, 255, 0))
        
        # 绘制信息面板
        self.motion_count = len(objects)
        self.frame_count += 1
        
        # 半透明背景
        overlay = result.copy()
        cv2.rectangle(overlay, (10, 10), (300, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, result, 0.4, 0, result)
        
        # 添加中文信息
        info_lines = [
            f"检测方法: MOG2背景差分",
            f"运动物体: {self.motion_count}个",
            f"灵敏度: {self.threshold}",
            f"最小面积: {self.min_area}",
            f"帧数: {self.frame_count}"
        ]
        
        y_pos = 30
        for line in info_lines:
            result = self.put_chinese_text(result, line, (20, y_pos), 
                                          self.font_small, (0, 255, 0))
            y_pos += 25
        
        return result


def main():
    print("=" * 70)
    print("实时摄像头运动检测（中文版）")
    print("=" * 70)
    print("\n正在初始化摄像头...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("错误: 无法打开摄像头")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("摄像头初始化成功!")
    print("\n操作说明:")
    print("  - 按 'q' 退出")
    print("  - 按 's' 保存截图")
    print("  - 按 'r' 重置背景\n")
    
    detector = ChineseMotionDetector()
    save_dir = "motion_captures"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # 检测运动
        mask = detector.detect_motion(frame)
        objects = detector.find_objects(mask)
        result = detector.draw_results(frame, objects)
        
        # 显示结果
        cv2.imshow('运动检测 (按Q退出)', result)
        cv2.imshow('运动掩码', mask)
        
        # 按键处理
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n退出程序...")
            break
        elif key == ord('s'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{save_dir}/motion_{timestamp}.jpg"
            cv2.imwrite(filename, result)
            print(f"已保存: {filename}")
        elif key == ord('r'):
            detector.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=16, detectShadows=True
            )
            print("背景模型已重置")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 70)
    print("统计信息:")
    print(f"  总帧数: {detector.frame_count}")
    print(f"  最后检测到: {detector.motion_count}个运动物体")
    print("=" * 70)


if __name__ == "__main__":
    main()
