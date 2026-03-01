"""
MOG2 vs KNN 算法对比Demo
=========================

直观对比两种背景差分算法的效果和性能

功能：
1. 并排显示MOG2和KNN的检测结果
2. 实时显示性能指标（FPS、检测数量）
3. 可调节参数实时观察效果
4. 保存对比结果

操作：
- 按 'q': 退出
- 按 's': 保存对比图
- 按 '1': 增加MOG2阈值
- 按 '2': 减少MOG2阈值
- 按 '3': 增加KNN阈值
- 按 '4': 减少KNN阈值
- 按 'r': 重置两个模型

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import time
from datetime import datetime


class AlgorithmComparator:
    """算法对比器"""
    
    def __init__(self):
        # MOG2参数
        self.mog2_history = 500
        self.mog2_var_threshold = 16
        
        # KNN参数
        self.knn_history = 500
        self.knn_dist_threshold = 400
        
        # 创建背景减除器
        self.reset_models()
        
        # 性能统计
        self.mog2_fps = 0
        self.knn_fps = 0
        self.mog2_objects = 0
        self.knn_objects = 0
        
        # 形态学核
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    def reset_models(self):
        """重置背景模型"""
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=self.mog2_history,
            varThreshold=self.mog2_var_threshold,
            detectShadows=True
        )
        
        self.knn = cv2.createBackgroundSubtractorKNN(
            history=self.knn_history,
            dist2Threshold=self.knn_dist_threshold,
            detectShadows=True
        )
        print("Models reset")
    
    def adjust_mog2_threshold(self, delta):
        """调整MOG2阈值"""
        self.mog2_var_threshold = max(4, min(100, self.mog2_var_threshold + delta))
        self.mog2.setVarThreshold(self.mog2_var_threshold)
        print(f"MOG2 varThreshold: {self.mog2_var_threshold}")
    
    def adjust_knn_threshold(self, delta):
        """调整KNN阈值"""
        self.knn_dist_threshold = max(100, min(2000, self.knn_dist_threshold + delta))
        self.knn.setDist2Threshold(self.knn_dist_threshold)
        print(f"KNN dist2Threshold: {self.knn_dist_threshold}")
    
    def process_frame(self, frame):
        """处理单帧"""
        # MOG2处理
        start_time = time.time()
        fg_mask_mog2 = self.mog2.apply(frame)
        mog2_time = time.time() - start_time
        
        # KNN处理
        start_time = time.time()
        fg_mask_knn = self.knn.apply(frame)
        knn_time = time.time() - start_time
        
        # 计算FPS
        self.mog2_fps = 1.0 / mog2_time if mog2_time > 0 else 0
        self.knn_fps = 1.0 / knn_time if knn_time > 0 else 0
        
        # 后处理
        fg_mask_mog2_clean = self.post_process(fg_mask_mog2)
        fg_mask_knn_clean = self.post_process(fg_mask_knn)
        
        # 统计运动物体
        self.mog2_objects = self.count_objects(fg_mask_mog2_clean)
        self.knn_objects = self.count_objects(fg_mask_knn_clean)
        
        return fg_mask_mog2, fg_mask_knn, fg_mask_mog2_clean, fg_mask_knn_clean
    
    def post_process(self, mask):
        """后处理掩码"""
        # 去除阴影
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        
        # 形态学处理
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        
        return mask
    
    def count_objects(self, mask):
        """统计运动物体数量"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        count = sum(1 for c in contours if cv2.contourArea(c) > 500)
        return count
    
    def create_comparison_view(self, frame, fg_mog2, fg_knn, fg_mog2_clean, fg_knn_clean):
        """创建对比视图"""
        h, w = frame.shape[:2]
        
        # 创建大画布
        canvas = np.zeros((h * 2, w * 3, 3), dtype=np.uint8)
        
        # 原始帧（左上）
        canvas[0:h, 0:w] = frame
        self.add_text(canvas, "Original Frame", (10, 30), (255, 255, 255))
        
        # MOG2原始掩码（中上）
        fg_mog2_color = cv2.cvtColor(fg_mog2, cv2.COLOR_GRAY2BGR)
        canvas[0:h, w:w*2] = fg_mog2_color
        self.add_text(canvas, "MOG2 Raw Mask", (w+10, 30), (0, 255, 0))
        
        # KNN原始掩码（右上）
        fg_knn_color = cv2.cvtColor(fg_knn, cv2.COLOR_GRAY2BGR)
        canvas[0:h, w*2:w*3] = fg_knn_color
        self.add_text(canvas, "KNN Raw Mask", (w*2+10, 30), (0, 255, 255))
        
        # MOG2处理后（左下）
        fg_mog2_clean_color = cv2.cvtColor(fg_mog2_clean, cv2.COLOR_GRAY2BGR)
        canvas[h:h*2, 0:w] = fg_mog2_clean_color
        self.add_text(canvas, f"MOG2 Processed", (10, h+30), (0, 255, 0))
        self.add_text(canvas, f"Objects: {self.mog2_objects}", (10, h+60), (0, 255, 0))
        self.add_text(canvas, f"FPS: {self.mog2_fps:.1f}", (10, h+90), (0, 255, 0))
        
        # KNN处理后（中下）
        fg_knn_clean_color = cv2.cvtColor(fg_knn_clean, cv2.COLOR_GRAY2BGR)
        canvas[h:h*2, w:w*2] = fg_knn_clean_color
        self.add_text(canvas, f"KNN Processed", (w+10, h+30), (0, 255, 255))
        self.add_text(canvas, f"Objects: {self.knn_objects}", (w+10, h+60), (0, 255, 255))
        self.add_text(canvas, f"FPS: {self.knn_fps:.1f}", (w+10, h+90), (0, 255, 255))
        
        # 参数信息（右下）
        info_panel = np.zeros((h, w, 3), dtype=np.uint8)
        
        info_lines = [
            "Algorithm Comparison",
            "",
            "MOG2 Parameters:",
            f"  varThreshold: {self.mog2_var_threshold}",
            f"  history: {self.mog2_history}",
            "",
            "KNN Parameters:",
            f"  dist2Threshold: {self.knn_dist_threshold}",
            f"  history: {self.knn_history}",
            "",
            "Controls:",
            "  1/2: MOG2 threshold +/-",
            "  3/4: KNN threshold +/-",
            "  r: Reset models",
            "  s: Save comparison",
            "  q: Quit"
        ]
        
        y_pos = 30
        for line in info_lines:
            color = (255, 255, 255) if line else (100, 100, 100)
            cv2.putText(info_panel, line, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_pos += 25
        
        canvas[h:h*2, w*2:w*3] = info_panel
        
        return canvas
    
    def add_text(self, img, text, position, color):
        """添加文本"""
        cv2.putText(img, text, position,
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    print("=" * 70)
    print("MOG2 vs KNN Algorithm Comparison")
    print("=" * 70)
    print("\nInitializing camera...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("Camera initialized!")
    print("\nControls:")
    print("  1/2: Adjust MOG2 threshold")
    print("  3/4: Adjust KNN threshold")
    print("  r: Reset models")
    print("  s: Save comparison")
    print("  q: Quit\n")
    
    comparator = AlgorithmComparator()
    save_dir = "comparison_results"
    import os
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # 处理帧
        fg_mog2, fg_knn, fg_mog2_clean, fg_knn_clean = comparator.process_frame(frame)
        
        # 创建对比视图
        comparison = comparator.create_comparison_view(
            frame, fg_mog2, fg_knn, fg_mog2_clean, fg_knn_clean
        )
        
        # 显示
        cv2.imshow('MOG2 vs KNN Comparison', comparison)
        
        # 按键处理
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\nExiting...")
            break
        elif key == ord('1'):
            comparator.adjust_mog2_threshold(4)
        elif key == ord('2'):
            comparator.adjust_mog2_threshold(-4)
        elif key == ord('3'):
            comparator.adjust_knn_threshold(100)
        elif key == ord('4'):
            comparator.adjust_knn_threshold(-100)
        elif key == ord('r'):
            comparator.reset_models()
        elif key == ord('s'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{save_dir}/comparison_{timestamp}.jpg"
            cv2.imwrite(filename, comparison)
            print(f"Saved: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 70)
    print("Comparison Summary:")
    print(f"  MOG2 - Objects: {comparator.mog2_objects}, FPS: {comparator.mog2_fps:.1f}")
    print(f"  KNN  - Objects: {comparator.knn_objects}, FPS: {comparator.knn_fps:.1f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
