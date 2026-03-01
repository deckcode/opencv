"""
简单摄像头运动检测
==================

最简单的实时运动检测示例
适合快速测试和学习

操作：
    - 按 'q' 退出
    - 按 's' 保存截图

作者：OpenCV教学示例
"""

import cv2
import numpy as np
from datetime import datetime

def main():
    print("Starting camera motion detection...")
    print("Press 'q' to quit, 's' to save screenshot")
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Cannot open camera!")
        return
    
    # 创建背景减除器
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=16,
        detectShadows=True
    )
    
    # 形态学核
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    frame_count = 0
    
    while True:
        # 读取帧
        ret, frame = cap.read()
        if not ret:
            break
        
        # 镜像翻转
        frame = cv2.flip(frame, 1)
        frame_count += 1
        
        # 背景差分
        fg_mask = bg_subtractor.apply(frame)
        
        # 去除阴影
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        
        # 形态学处理
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 绘制运动物体
        motion_count = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # 过滤小区域
                x, y, w, h = cv2.boundingRect(contour)
                
                # 绘制绿色边界框
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # 添加标签
                motion_count += 1
                label = f"Motion {motion_count}"
                cv2.putText(frame, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 显示信息
        info_text = f"Objects: {motion_count} | Frame: {frame_count}"
        cv2.putText(frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 显示结果
        cv2.imshow('Motion Detection (Press Q to quit)', frame)
        
        # 显示运动掩码
        cv2.imshow('Motion Mask', fg_mask)
        
        # 按键处理
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"capture_{timestamp}.jpg", frame)
            print(f"Saved: capture_{timestamp}.jpg")
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print("Program ended")


if __name__ == "__main__":
    main()
