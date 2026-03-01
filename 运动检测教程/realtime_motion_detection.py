"""
实时摄像头运动检测Demo
======================

应用场景：
    使用Mac摄像头实时捕捉画面中的运动物体
    对检测到的运动物体添加边界框和标签
    
功能特点：
    1. 实时视频流处理
    2. 多种运动检测算法可选
    3. 可调节的灵敏度参数
    4. 运动物体计数和统计
    5. 按键交互控制
    
操作说明：
    - 按 'q' 或 'ESC': 退出程序
    - 按 '1': 使用相邻帧差分法
    - 按 '2': 使用三帧差分法
    - 按 '3': 使用MOG2背景差分
    - 按 '4': 使用KNN背景差分
    - 按 '+': 增加灵敏度（降低阈值）
    - 按 '-': 降低灵敏度（提高阈值）
    - 按 's': 保存当前帧
    - 按 'r': 重置背景模型
    - 按 'h': 显示/隐藏帮助信息

作者：OpenCV教学示例
"""

import cv2
import numpy as np
from datetime import datetime
import os
from PIL import Image, ImageDraw, ImageFont
import platform

class MotionDetector:
    """运动检测器类"""
    
    def __init__(self, method='mog2'):
        """
        初始化运动检测器
        
        参数:
            method: 检测方法 ('adjacent', 'three_frame', 'mog2', 'knn')
        """
        self.method = method
        self.threshold = 30  # 二值化阈值
        self.min_area = 500  # 最小运动区域面积
        self.max_area = 50000  # 最大运动区域面积
        
        # 存储历史帧
        self.prev_frame = None
        self.prev_prev_frame = None
        
        # 背景减除器
        self.bg_subtractor_mog2 = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=16,
            detectShadows=True
        )
        
        self.bg_subtractor_knn = cv2.createBackgroundSubtractorKNN(
            history=500,
            dist2Threshold=400,
            detectShadows=True
        )
        
        # 形态学核
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # 统计信息
        self.motion_count = 0
        self.total_frames = 0
        
        # 显示设置
        self.show_help = True
        
        # 设置中文字体
        self.setup_chinese_font()
    
    def setup_chinese_font(self):
        """设置中文字体"""
        system = platform.system()
        try:
            if system == 'Darwin':  # macOS
                font_path = '/System/Library/Fonts/PingFang.ttc'
            elif system == 'Windows':
                font_path = 'C:/Windows/Fonts/msyh.ttc'  # 微软雅黑
            else:  # Linux
                font_path = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
            
            self.font_small = ImageFont.truetype(font_path, 16)
            self.font_medium = ImageFont.truetype(font_path, 20)
            self.font_large = ImageFont.truetype(font_path, 24)
        except:
            # 如果加载失败，使用默认字体
            self.font_small = ImageFont.load_default()
            self.font_medium = ImageFont.load_default()
            self.font_large = ImageFont.load_default()
            print("警告: 无法加载中文字体，将使用英文显示")
    
    def put_chinese_text(self, img, text, position, font, color=(0, 255, 0)):
        """
        在图像上绘制中文文本
        
        参数:
            img: OpenCV图像 (BGR)
            text: 要显示的文本
            position: 文本位置 (x, y)
            font: PIL字体对象
            color: 文本颜色 (B, G, R)
        """
        # 转换为PIL图像
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        # 转换颜色 BGR -> RGB
        color_rgb = (color[2], color[1], color[0])
        
        # 绘制文本
        draw.text(position, text, font=font, fill=color_rgb)
        
        # 转换回OpenCV格式
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        img[:] = img_cv
        
        return img
        
    def set_method(self, method):
        """切换检测方法"""
        self.method = method
        print(f"Switched to: {self.get_method_name()}")
        
    def get_method_name(self):
        """获取方法名称"""
        names = {
            'adjacent': 'Adjacent Frame Diff',
            'three_frame': 'Three Frame Diff',
            'mog2': 'MOG2 Background Sub',
            'knn': 'KNN Background Sub'
        }
        return names.get(self.method, 'Unknown')
    
    def adjust_sensitivity(self, delta):
        """调整灵敏度"""
        self.threshold = max(10, min(100, self.threshold + delta))
        print(f"Sensitivity threshold: {self.threshold}")
    
    def reset_background(self):
        """重置背景模型"""
        self.bg_subtractor_mog2 = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=16,
            detectShadows=True
        )
        self.bg_subtractor_knn = cv2.createBackgroundSubtractorKNN(
            history=500,
            dist2Threshold=400,
            detectShadows=True
        )
        print("Background model reset")
    
    def preprocess_frame(self, frame):
        """预处理帧"""
        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 高斯模糊降噪
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        return blurred
    
    def detect_adjacent_frame(self, frame):
        """相邻帧差分法"""
        gray = self.preprocess_frame(frame)
        
        if self.prev_frame is None:
            self.prev_frame = gray
            return np.zeros_like(gray)
        
        # 计算差分
        diff = cv2.absdiff(gray, self.prev_frame)
        
        # 更新历史帧
        self.prev_frame = gray
        
        # 二值化
        _, thresh = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        
        return thresh
    
    def detect_three_frame(self, frame):
        """三帧差分法"""
        gray = self.preprocess_frame(frame)
        
        if self.prev_frame is None:
            self.prev_frame = gray
            return np.zeros_like(gray)
        
        if self.prev_prev_frame is None:
            self.prev_prev_frame = self.prev_frame
            self.prev_frame = gray
            return np.zeros_like(gray)
        
        # 第一次差分
        diff1 = cv2.absdiff(gray, self.prev_frame)
        _, thresh1 = cv2.threshold(diff1, self.threshold, 255, cv2.THRESH_BINARY)
        
        # 第二次差分
        diff2 = cv2.absdiff(self.prev_frame, self.prev_prev_frame)
        _, thresh2 = cv2.threshold(diff2, self.threshold, 255, cv2.THRESH_BINARY)
        
        # 逻辑与
        motion = cv2.bitwise_and(thresh1, thresh2)
        
        # 更新历史帧
        self.prev_prev_frame = self.prev_frame
        self.prev_frame = gray
        
        return motion
    
    def detect_mog2(self, frame):
        """MOG2背景差分"""
        # 应用背景减除器
        fg_mask = self.bg_subtractor_mog2.apply(frame)
        
        # 去除阴影（阴影值为127）
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        
        return fg_mask
    
    def detect_knn(self, frame):
        """KNN背景差分"""
        # 应用背景减除器
        fg_mask = self.bg_subtractor_knn.apply(frame)
        
        # 去除阴影
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        
        return fg_mask
    
    def post_process(self, mask):
        """后处理：形态学操作"""
        # 开运算去噪
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        
        # 闭运算填充空洞
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        
        # 膨胀增强
        mask = cv2.dilate(mask, self.kernel, iterations=1)
        
        return mask
    
    def detect_motion(self, frame):
        """检测运动"""
        # 根据方法选择检测算法
        if self.method == 'adjacent':
            mask = self.detect_adjacent_frame(frame)
        elif self.method == 'three_frame':
            mask = self.detect_three_frame(frame)
        elif self.method == 'mog2':
            mask = self.detect_mog2(frame)
        elif self.method == 'knn':
            mask = self.detect_knn(frame)
        else:
            mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
        
        # 后处理
        mask = self.post_process(mask)
        
        return mask
    
    def find_motion_objects(self, mask):
        """查找运动物体"""
        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 过滤轮廓
        motion_objects = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(contour)
                motion_objects.append({
                    'bbox': (x, y, w, h),
                    'area': area,
                    'contour': contour
                })
        
        return motion_objects
    
    def draw_results(self, frame, motion_objects, mask):
        """绘制检测结果"""
        result = frame.copy()
        
        # 绘制运动物体
        for i, obj in enumerate(motion_objects):
            x, y, w, h = obj['bbox']
            area = obj['area']
            
            # 绘制边界框
            cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # 绘制标签
            label = f"Object {i+1}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # 标签背景
            cv2.rectangle(result, (x, y-label_size[1]-10), 
                         (x+label_size[0]+10, y), (0, 255, 0), -1)
            
            # 标签文字
            cv2.putText(result, label, (x+5, y-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            # 面积信息
            area_text = f"{int(area)}"
            cv2.putText(result, area_text, (x+5, y+h-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # 更新统计
        self.motion_count = len(motion_objects)
        self.total_frames += 1
        
        # 绘制信息面板
        self.draw_info_panel(result, mask)
        
        return result
    
    def draw_info_panel(self, frame, mask):
        """绘制信息面板"""
        h, w = frame.shape[:2]
        
        # 半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 180), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # 信息文本（使用英文避免乱码）
        y_offset = 30
        line_height = 25
        
        info_lines = [
            f"Method: {self.get_method_name()}",
            f"Motion Objects: {self.motion_count}",
            f"Threshold: {self.threshold}",
            f"Min Area: {self.min_area}",
            f"Frame: {self.total_frames}",
            f"FPS: {cv2.getTickFrequency() / (cv2.getTickCount() - self.tick) if hasattr(self, 'tick') else 0:.1f}"
        ]
        
        for i, line in enumerate(info_lines):
            cv2.putText(frame, line, (20, y_offset + i * line_height),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # 显示帮助信息
        if self.show_help:
            help_y = h - 180
            help_lines = [
                "Controls:",
                "1-4: Switch method",
                "+/-: Adjust sensitivity",
                "s: Save frame",
                "r: Reset background",
                "h: Toggle help",
                "q/ESC: Quit"
            ]
            
            # 帮助背景
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, help_y-10), (250, h-10), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            for i, line in enumerate(help_lines):
                cv2.putText(frame, line, (20, help_y + i * 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # 显示运动掩码（小窗口）
        mask_small = cv2.resize(mask, (160, 120))
        mask_color = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)
        frame[10:130, w-170:w-10] = mask_color


def main():
    """主函数"""
    print("=" * 70)
    print("Real-time Camera Motion Detection")
    print("=" * 70)
    print("\nInitializing camera...")
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot open camera")
        print("Please check:")
        print("  1. Camera is connected")
        print("  2. Camera permission is granted")
        print("  3. No other program is using the camera")
        return
    
    # 设置摄像头参数
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("Camera initialized successfully!")
    print(f"Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"FPS: {int(cap.get(cv2.CAP_PROP_FPS))}")
    
    # 创建运动检测器
    detector = MotionDetector(method='mog2')
    
    print("\nStarting motion detection...")
    print("Press 'h' to show help")
    print("Press 'q' or 'ESC' to quit\n")
    
    # 创建保存目录
    save_dir = "motion_captures"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 主循环
    while True:
        detector.tick = cv2.getTickCount()
        
        # 读取帧
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read frame")
            break
        
        # 镜像翻转（更自然）
        frame = cv2.flip(frame, 1)
        
        # 检测运动
        mask = detector.detect_motion(frame)
        
        # 查找运动物体
        motion_objects = detector.find_motion_objects(mask)
        
        # 绘制结果
        result = detector.draw_results(frame, motion_objects, mask)
        
        # 显示结果
        cv2.imshow('Motion Detection', result)
        
        # 处理按键
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == 27:  # q 或 ESC
            print("\nExiting...")
            break
        elif key == ord('1'):
            detector.set_method('adjacent')
        elif key == ord('2'):
            detector.set_method('three_frame')
        elif key == ord('3'):
            detector.set_method('mog2')
        elif key == ord('4'):
            detector.set_method('knn')
        elif key == ord('+') or key == ord('='):
            detector.adjust_sensitivity(-5)
        elif key == ord('-') or key == ord('_'):
            detector.adjust_sensitivity(5)
        elif key == ord('s'):
            # 保存当前帧
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{save_dir}/motion_{timestamp}.jpg"
            cv2.imwrite(filename, result)
            print(f"Saved: {filename}")
        elif key == ord('r'):
            detector.reset_background()
        elif key == ord('h'):
            detector.show_help = not detector.show_help
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 70)
    print("Statistics:")
    print(f"  Total frames: {detector.total_frames}")
    print(f"  Detection method: {detector.get_method_name()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
