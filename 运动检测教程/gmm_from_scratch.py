"""
从零实现GMM背景差分算法
========================

高斯混合模型（Gaussian Mixture Model）背景差分的完整实现

核心概念：
1. 每个像素用K个高斯分布建模
2. 每个高斯分布有：权重(w)、均值(μ)、方差(σ²)
3. 根据匹配情况更新模型
4. 按w/σ排序，选择前B个作为背景

作者：OpenCV教学示例
"""

import numpy as np
import cv2


class GaussianMixture:
    """单个像素的高斯混合模型"""
    
    def __init__(self, K=3, learning_rate=0.01, threshold=2.5):
        """
        初始化高斯混合模型
        
        参数:
            K: 高斯分布的数量
            learning_rate: 学习率 (α)
            threshold: 匹配阈值（标准差的倍数）
        """
        self.K = K
        self.alpha = learning_rate
        self.threshold = threshold
        
        # 初始化K个高斯分布
        # weights: 权重
        # means: 均值
        # variances: 方差
        self.weights = np.ones(K) / K
        self.means = np.zeros(K)
        self.variances = np.ones(K) * 100  # 初始大方差
        
        # 背景阈值（权重累积和）
        self.T = 0.7
    
    def match(self, value):
        """
        检查新值是否匹配现有高斯分布
        
        返回: (是否匹配, 匹配的索引)
        """
        for i in range(self.K):
            # 计算马氏距离
            distance = abs(value - self.means[i])
            
            # 判断是否在threshold倍标准差内
            if distance < self.threshold * np.sqrt(self.variances[i]):
                return True, i
        
        return False, -1
    
    def update(self, value):
        """
        更新高斯混合模型
        
        返回: 是否为背景
        """
        matched, match_idx = self.match(value)
        
        if matched:
            # 匹配成功，更新匹配的高斯分布
            
            # 计算学习率ρ
            rho = self.alpha * self._gaussian_pdf(value, match_idx)
            
            # 更新权重
            self.weights[match_idx] += self.alpha * (1 - self.weights[match_idx])
            
            # 更新均值
            self.means[match_idx] = (1 - rho) * self.means[match_idx] + rho * value
            
            # 更新方差
            diff = value - self.means[match_idx]
            self.variances[match_idx] = (1 - rho) * self.variances[match_idx] + rho * (diff ** 2)
            
            # 其他高斯分布权重衰减
            for i in range(self.K):
                if i != match_idx:
                    self.weights[i] *= (1 - self.alpha)
        
        else:
            # 匹配失败，替换权重最小的高斯分布
            min_idx = np.argmin(self.weights)
            
            self.weights[min_idx] = 0.01  # 低初始权重
            self.means[min_idx] = value
            self.variances[min_idx] = 100  # 高初始方差
        
        # 归一化权重
        self.weights /= np.sum(self.weights)
        
        # 判断是否为背景
        return self._is_background(matched, match_idx)
    
    def _gaussian_pdf(self, value, idx):
        """计算高斯概率密度"""
        mean = self.means[idx]
        var = self.variances[idx]
        
        # 避免除零
        if var < 1e-6:
            var = 1e-6
        
        # 高斯概率密度函数
        coeff = 1.0 / np.sqrt(2 * np.pi * var)
        exponent = -((value - mean) ** 2) / (2 * var)
        
        return coeff * np.exp(exponent)
    
    def _is_background(self, matched, match_idx):
        """
        判断是否为背景
        
        策略：按w/σ排序，选择前B个作为背景
        """
        # 计算每个高斯分布的优先级 (w/σ)
        priorities = self.weights / np.sqrt(self.variances)
        
        # 排序（降序）
        sorted_indices = np.argsort(priorities)[::-1]
        
        # 计算累积权重
        cumsum = 0
        background_indices = []
        
        for idx in sorted_indices:
            cumsum += self.weights[idx]
            background_indices.append(idx)
            
            if cumsum > self.T:
                break
        
        # 判断匹配的高斯分布是否在背景中
        if matched and match_idx in background_indices:
            return True
        else:
            return False


class GMMBackgroundSubtractor:
    """GMM背景差分器"""
    
    def __init__(self, K=3, learning_rate=0.01, threshold=2.5):
        """
        初始化GMM背景差分器
        
        参数:
            K: 每个像素的高斯分布数量
            learning_rate: 学习率
            threshold: 匹配阈值
        """
        self.K = K
        self.learning_rate = learning_rate
        self.threshold = threshold
        
        # 像素级的高斯混合模型（延迟初始化）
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
                    self.pixel_models[i, j] = GaussianMixture(
                        K=self.K,
                        learning_rate=self.learning_rate,
                        threshold=self.threshold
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
                
                # 选择权重最大的高斯分布的均值作为背景
                max_weight_idx = np.argmax(model.weights)
                background[i, j] = int(model.means[max_weight_idx])
        
        return background


def demo_gmm():
    """演示GMM算法"""
    print("=" * 70)
    print("GMM Background Subtraction Demo (From Scratch)")
    print("=" * 70)
    print("\nInitializing...")
    
    # 创建GMM背景差分器
    gmm = GMMBackgroundSubtractor(
        K=3,                    # 3个高斯分布
        learning_rate=0.01,     # 学习率
        threshold=2.5           # 2.5倍标准差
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
    
    print("\nNote: GMM from scratch is slow, please be patient...")
    print("Press 'q' to quit\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        frame_count += 1
        
        # 应用GMM
        import time
        start = time.time()
        fg_mask = gmm.apply(frame)
        process_time = time.time() - start
        
        # 获取背景模型
        background = gmm.get_background_model()
        
        # 显示信息
        info_text = f"Frame: {frame_count} | Time: {process_time:.2f}s | FPS: {1/process_time:.1f}"
        cv2.putText(frame, info_text, (10, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # 显示结果
        cv2.imshow('Original', frame)
        cv2.imshow('Foreground Mask (GMM)', fg_mask)
        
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
    demo_gmm()
