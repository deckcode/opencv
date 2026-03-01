"""
从零实现KNN背景差分算法
========================

K近邻（K-Nearest Neighbors）背景差分的完整实现

核心概念：
1. 每个像素维护N个历史样本
2. 计算新像素与所有样本的距离
3. 选择K个最近的样本
4. 如果平均距离小于阈值，判定为背景

作者：OpenCV教学示例
"""

import numpy as np
import cv2
from collections import deque


class KNNPixelModel:
    """单个像素的KNN模型"""
    
    def __init__(self, N=20, K=2, threshold=20, update_prob=0.05):
        """
        初始化KNN像素模型
        
        参数:
            N: 样本集大小
            K: K近邻数量
            threshold: 距离阈值
            update_prob: 背景更新概率
        """
        self.N = N
        self.K = K
        self.threshold = threshold
        self.update_prob = update_prob
        
        # 样本集（使用deque实现固定大小队列）
        self.samples = deque(maxlen=N)
        
        # 初始化标志
        self.initialized = False
    
    def update(self, value):
        """
        更新模型并判断是否为背景
        
        参数:
            value: 新的像素值
        
        返回:
            is_background: 是否为背景
        """
        # 初始化阶段：收集样本
        if not self.initialized:
            self.samples.append(value)
            
            if len(self.samples) >= self.N:
                self.initialized = True
            
            # 初始化阶段都认为是背景
            return True
        
        # 计算与所有样本的距离
        distances = []
        for sample in self.samples:
            dist = abs(float(value) - float(sample))
            distances.append(dist)
        
        # 排序并取前K个
        distances.sort()
        k_nearest_distances = distances[:self.K]
        
        # 计算平均距离
        avg_distance = np.mean(k_nearest_distances)
        
        # 判断是否为背景
        is_background = avg_distance < self.threshold
        
        # 如果是背景，有概率更新样本集
        if is_background:
            if np.random.random() < self.update_prob:
                # 随机替换一个样本
                self.samples.append(value)
        
        return is_background


class KNNBackgroundSubtractor:
    """KNN背景差分器"""
    
    def __init__(self, N=20, K=2, threshold=20, update_prob=0.05):
        """
        初始化KNN背景差分器
        
        参数:
            N: 每个像素的样本数量
            K: K近邻数量
            threshold: 距离阈值
            update_prob: 更新概率
        """
        self.N = N
        self.K = K
        self.threshold = threshold
        self.update_prob = update_prob
        
        # 像素级的KNN模型（延迟初始化）
        self.pixel_models = None
        
        # 统计信息
        self.frame_count = 0
    
    def apply(self, frame):
        """
        应用背景差分
        
        参数:
            frame: 输入帧（灰度图或彩色图）
        
        返回:
            fg_mask: 前景掩码（0=背景，255=前景）
        """
        # 转换为灰度图
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        h, w = gray.shape
        
        # 初始化像素模型
        if self.pixel_models is None:
            print(f"Initializing pixel models for {h}x{w} image...")
            self.pixel_models = np.empty((h, w), dtype=object)
            for i in range(h):
                for j in range(w):
                    self.pixel_models[i, j] = KNNPixelModel(
                        N=self.N,
                        K=self.K,
                        threshold=self.threshold,
                        update_prob=self.update_prob
                    )
            print("Initialization complete!")
        
        # 检查尺寸是否匹配
        if self.pixel_models.shape != (h, w):
            print(f"Warning: Frame size changed from {self.pixel_models.shape} to ({h}, {w})")
            print("Reinitializing models...")
            self.pixel_models = None
            return self.apply(frame)  # 递归调用重新初始化
        
        # 创建前景掩码
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        
        # 处理每个像素（注意：range(h)生成0到h-1）
        for i in range(h):
            for j in range(w):
                pixel_value = float(gray[i, j])
                
                # 更新模型并判断
                is_background = self.pixel_models[i, j].update(pixel_value)
                
                if not is_background:
                    fg_mask[i, j] = 255
        
        self.frame_count += 1
        
        return fg_mask
    
    def get_background_model(self):
        """
        获取当前背景模型（用于可视化）
        
        返回:
            background: 背景图像
        """
        if self.pixel_models is None:
            return None
        
        h, w = self.pixel_models.shape
        background = np.zeros((h, w), dtype=np.uint8)
        
        for i in range(h):
            for j in range(w):
                model = self.pixel_models[i, j]
                
                if model.initialized and len(model.samples) > 0:
                    # 使用样本的中位数作为背景
                    background[i, j] = int(np.median(list(model.samples)))
        
        return background


def demo_knn():
    """演示KNN算法"""
    print("=" * 70)
    print("KNN Background Subtraction Demo (From Scratch)")
    print("=" * 70)
    print("\nInitializing...")
    
    # 创建KNN背景差分器
    knn = KNNBackgroundSubtractor(
        N=20,                   # 20个样本
        K=2,                    # 2近邻
        threshold=20,           # 距离阈值
        update_prob=0.05        # 5%更新概率
    )
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return
    
    # 降低分辨率以提高速度
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    
    # 读取一帧检查实际分辨率
    ret, test_frame = cap.read()
    if ret:
        actual_h, actual_w = test_frame.shape[:2]
        print(f"Camera opened successfully!")
        print(f"Requested: 320x240")
        print(f"Actual: {actual_w}x{actual_h}")
    else:
        print("Error: Cannot read from camera")
        cap.release()
        return
    
    print("\nNote: KNN from scratch is slow, please be patient...")
    print("Press 'q' to quit\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        frame_count += 1
        
        # 应用KNN
        import time
        start = time.time()
        fg_mask = knn.apply(frame)
        process_time = time.time() - start
        
        # 获取背景模型
        background = knn.get_background_model()
        
        # 显示信息
        info_text = f"Frame: {frame_count} | Time: {process_time:.2f}s | FPS: {1/process_time:.1f}"
        cv2.putText(frame, info_text, (10, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # 显示结果
        cv2.imshow('Original', frame)
        cv2.imshow('Foreground Mask (KNN)', fg_mask)
        
        if background is not None:
            cv2.imshow('Background Model', background)
        
        # 每10帧打印一次进度
        if frame_count % 10 == 0:
            print(f"Processed {frame_count} frames, FPS: {1/process_time:.1f}")
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nTotal frames processed: {frame_count}")


if __name__ == "__main__":
    demo_knn()
