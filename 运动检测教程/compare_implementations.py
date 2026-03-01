"""
对比自实现算法与OpenCV实现
============================

并排对比：
1. 自实现GMM vs OpenCV MOG2
2. 自实现KNN vs OpenCV KNN
3. 性能和效果对比

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import time
from gmm_from_scratch import GMMBackgroundSubtractor
from knn_from_scratch import KNNBackgroundSubtractor


class AlgorithmComparison:
    """算法对比器"""
    
    def __init__(self, algorithm='gmm'):
        """
        初始化对比器
        
        参数:
            algorithm: 'gmm' 或 'knn'
        """
        self.algorithm = algorithm
        
        if algorithm == 'gmm':
            print("Comparing GMM implementations...")
            # 自实现GMM
            self.custom = GMMBackgroundSubtractor(
                K=3,
                learning_rate=0.01,
                threshold=2.5
            )
            
            # OpenCV MOG2
            self.opencv = cv2.createBackgroundSubtractorMOG2(
                history=500,
                varThreshold=16,
                detectShadows=False
            )
            
            self.name_custom = "Custom GMM"
            self.name_opencv = "OpenCV MOG2"
        
        else:  # knn
            print("Comparing KNN implementations...")
            # 自实现KNN
            self.custom = KNNBackgroundSubtractor(
                N=20,
                K=2,
                threshold=20,
                update_prob=0.05
            )
            
            # OpenCV KNN
            self.opencv = cv2.createBackgroundSubtractorKNN(
                history=500,
                dist2Threshold=400,
                detectShadows=False
            )
            
            self.name_custom = "Custom KNN"
            self.name_opencv = "OpenCV KNN"
        
        # 性能统计
        self.custom_times = []
        self.opencv_times = []
        self.frame_count = 0
    
    def process_frame(self, frame):
        """处理单帧并对比"""
        # 自实现算法
        start = time.time()
        fg_custom = self.custom.apply(frame)
        custom_time = time.time() - start
        self.custom_times.append(custom_time)
        
        # OpenCV实现
        start = time.time()
        fg_opencv = self.opencv.apply(frame)
        opencv_time = time.time() - start
        self.opencv_times.append(opencv_time)
        
        self.frame_count += 1
        
        # 获取背景模型
        bg_custom = self.custom.get_background_model()
        bg_opencv = self.opencv.getBackgroundImage()
        
        return fg_custom, fg_opencv, bg_custom, bg_opencv, custom_time, opencv_time
    
    def create_comparison_view(self, frame, fg_custom, fg_opencv, 
                               bg_custom, bg_opencv, custom_time, opencv_time):
        """创建对比视图"""
        h, w = frame.shape[:2]
        
        # 创建画布 (2行3列)
        canvas = np.zeros((h * 2, w * 3, 3), dtype=np.uint8)
        
        # 第一行：原始帧和前景掩码
        canvas[0:h, 0:w] = frame
        self.add_text(canvas, "Original Frame", (10, 30), (255, 255, 255))
        
        fg_custom_color = cv2.cvtColor(fg_custom, cv2.COLOR_GRAY2BGR)
        canvas[0:h, w:w*2] = fg_custom_color
        self.add_text(canvas, self.name_custom, (w+10, 30), (0, 255, 0))
        self.add_text(canvas, f"FPS: {1/custom_time:.1f}", (w+10, 60), (0, 255, 0))
        
        fg_opencv_color = cv2.cvtColor(fg_opencv, cv2.COLOR_GRAY2BGR)
        canvas[0:h, w*2:w*3] = fg_opencv_color
        self.add_text(canvas, self.name_opencv, (w*2+10, 30), (0, 255, 255))
        self.add_text(canvas, f"FPS: {1/opencv_time:.1f}", (w*2+10, 60), (0, 255, 255))
        
        # 第二行：背景模型和统计信息
        if bg_custom is not None:
            bg_custom_color = cv2.cvtColor(bg_custom, cv2.COLOR_GRAY2BGR)
            canvas[h:h*2, 0:w] = bg_custom_color
            self.add_text(canvas, "Custom Background", (10, h+30), (0, 255, 0))
        
        if bg_opencv is not None:
            if len(bg_opencv.shape) == 2:
                bg_opencv_color = cv2.cvtColor(bg_opencv, cv2.COLOR_GRAY2BGR)
            else:
                bg_opencv_color = bg_opencv
            canvas[h:h*2, w:w*2] = cv2.resize(bg_opencv_color, (w, h))
            self.add_text(canvas, "OpenCV Background", (w+10, h+30), (0, 255, 255))
        
        # 统计信息面板
        stats_panel = np.zeros((h, w, 3), dtype=np.uint8)
        
        # 计算平均性能
        avg_custom_time = np.mean(self.custom_times[-30:]) if self.custom_times else 0
        avg_opencv_time = np.mean(self.opencv_times[-30:]) if self.opencv_times else 0
        
        speedup = avg_custom_time / avg_opencv_time if avg_opencv_time > 0 else 0
        
        stats_lines = [
            f"Algorithm: {self.algorithm.upper()}",
            "",
            "Performance (avg 30 frames):",
            f"  {self.name_custom}:",
            f"    Time: {avg_custom_time*1000:.1f}ms",
            f"    FPS: {1/avg_custom_time:.1f}" if avg_custom_time > 0 else "    FPS: N/A",
            "",
            f"  {self.name_opencv}:",
            f"    Time: {avg_opencv_time*1000:.1f}ms",
            f"    FPS: {1/avg_opencv_time:.1f}" if avg_opencv_time > 0 else "    FPS: N/A",
            "",
            f"  OpenCV is {speedup:.1f}x faster",
            "",
            f"Total frames: {self.frame_count}",
            "",
            "Press 'q' to quit"
        ]
        
        y_pos = 30
        for line in stats_lines:
            color = (255, 255, 255) if line else (100, 100, 100)
            cv2.putText(stats_panel, line, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            y_pos += 20
        
        canvas[h:h*2, w*2:w*3] = stats_panel
        
        return canvas
    
    def add_text(self, img, text, position, color):
        """添加文本"""
        cv2.putText(img, text, position,
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main():
    print("=" * 70)
    print("Algorithm Implementation Comparison")
    print("=" * 70)
    print("\nChoose algorithm to compare:")
    print("  1. GMM (Custom vs OpenCV MOG2)")
    print("  2. KNN (Custom vs OpenCV KNN)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == '1':
        algorithm = 'gmm'
    elif choice == '2':
        algorithm = 'knn'
    else:
        print("Invalid choice, using GMM")
        algorithm = 'gmm'
    
    print(f"\nInitializing {algorithm.upper()} comparison...")
    
    # 创建对比器
    comparator = AlgorithmComparison(algorithm=algorithm)
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return
    
    # 降低分辨率以提高自实现算法的速度
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    
    print("Camera opened!")
    print("\nNote: Custom implementation is much slower than OpenCV")
    print("This is expected - OpenCV uses optimized C++ code")
    print("\nPress 'q' to quit\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # 处理帧
        fg_custom, fg_opencv, bg_custom, bg_opencv, custom_time, opencv_time = \
            comparator.process_frame(frame)
        
        # 创建对比视图
        comparison = comparator.create_comparison_view(
            frame, fg_custom, fg_opencv, bg_custom, bg_opencv,
            custom_time, opencv_time
        )
        
        # 显示
        cv2.imshow('Implementation Comparison', comparison)
        
        # 每30帧打印一次统计
        if comparator.frame_count % 30 == 0:
            avg_custom = np.mean(comparator.custom_times[-30:])
            avg_opencv = np.mean(comparator.opencv_times[-30:])
            speedup = avg_custom / avg_opencv if avg_opencv > 0 else 0
            
            print(f"Frame {comparator.frame_count}:")
            print(f"  Custom: {avg_custom*1000:.1f}ms ({1/avg_custom:.1f} FPS)")
            print(f"  OpenCV: {avg_opencv*1000:.1f}ms ({1/avg_opencv:.1f} FPS)")
            print(f"  Speedup: {speedup:.1f}x\n")
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # 最终统计
    print("\n" + "=" * 70)
    print("Final Statistics:")
    print("=" * 70)
    
    if comparator.custom_times and comparator.opencv_times:
        avg_custom = np.mean(comparator.custom_times)
        avg_opencv = np.mean(comparator.opencv_times)
        speedup = avg_custom / avg_opencv
        
        print(f"\nTotal frames processed: {comparator.frame_count}")
        print(f"\n{comparator.name_custom}:")
        print(f"  Average time: {avg_custom*1000:.1f}ms")
        print(f"  Average FPS: {1/avg_custom:.1f}")
        
        print(f"\n{comparator.name_opencv}:")
        print(f"  Average time: {avg_opencv*1000:.1f}ms")
        print(f"  Average FPS: {1/avg_opencv:.1f}")
        
        print(f"\nOpenCV is {speedup:.1f}x faster")
        print("\nThis is expected because:")
        print("  1. OpenCV uses optimized C++ code")
        print("  2. Custom Python implementation is for educational purposes")
        print("  3. OpenCV has hardware acceleration and SIMD optimizations")
    
    print("=" * 70)


if __name__ == "__main__":
    main()
