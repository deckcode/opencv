# GMM和KNN算法从零实现指南

## 目录
1. [GMM实现详解](#gmm实现详解)
2. [KNN实现详解](#knn实现详解)
3. [运行演示](#运行演示)
4. [性能分析](#性能分析)
5. [学习要点](#学习要点)

---

## GMM实现详解

### 1. 核心数据结构

#### GaussianMixture类（单个像素）

```python
class GaussianMixture:
    def __init__(self, K=3):
        self.K = K                          # 高斯分布数量
        self.weights = np.ones(K) / K       # 权重 w_i
        self.means = np.zeros(K)            # 均值 μ_i
        self.variances = np.ones(K) * 100   # 方差 σ²_i
```

**为什么这样初始化？**
- 权重均等：初始时不知道哪个分布更重要
- 均值为0：会在第一次更新时设置
- 方差很大：允许匹配更大范围的值

### 2. 匹配检测

```python
def match(self, value):
    for i in range(self.K):
        distance = abs(value - self.means[i])
        if distance < self.threshold * np.sqrt(self.variances[i]):
            return True, i
    return False, -1
```

**马氏距离判断**:
```
distance < threshold × σ
```

- threshold通常为2.5（覆盖98.8%的正态分布）
- 使用标准差归一化距离

### 3. 模型更新

#### 情况A：匹配成功

```python
# 1. 计算学习率ρ
rho = alpha * gaussian_pdf(value, match_idx)

# 2. 更新权重（增加）
weights[match_idx] += alpha * (1 - weights[match_idx])

# 3. 更新均值（移动平均）
means[match_idx] = (1 - rho) * means[match_idx] + rho * value

# 4. 更新方差（移动平均）
diff = value - means[match_idx]
variances[match_idx] = (1 - rho) * variances[match_idx] + rho * (diff ** 2)

# 5. 其他权重衰减
for i != match_idx:
    weights[i] *= (1 - alpha)
```

**关键点**:
- 学习率ρ与高斯概率成正比
- 匹配的分布权重增加
- 其他分布权重衰减
- 使用指数移动平均更新参数

#### 情况B：匹配失败

```python
# 替换权重最小的高斯分布
min_idx = argmin(weights)

weights[min_idx] = 0.01      # 低初始权重
means[min_idx] = value       # 新均值
variances[min_idx] = 100     # 高初始方差
```

### 4. 背景判断

```python
# 1. 计算优先级
priorities = weights / sqrt(variances)

# 2. 排序（降序）
sorted_indices = argsort(priorities)[::-1]

# 3. 累积权重
cumsum = 0
background_indices = []
for idx in sorted_indices:
    cumsum += weights[idx]
    background_indices.append(idx)
    if cumsum > T:  # T通常为0.7
        break

# 4. 判断
if matched and match_idx in background_indices:
    return True  # 背景
else:
    return False  # 前景
```

**为什么按w/σ排序？**
- w大：该分布出现频率高
- σ小：该分布稳定
- w/σ大：可靠的背景分布

### 5. 完整流程图

```
新像素值 X_t
    ↓
匹配检测
    ↓
匹配？ ─── 是 ──→ 更新匹配的高斯分布
    │              ↓
    │          更新权重、均值、方差
    │              ↓
    │          其他分布权重衰减
    │              ↓
    │          归一化权重
    │              ↓
    │          按w/σ排序
    │              ↓
    │          选择前B个作为背景
    │              ↓
    │          匹配的在背景中？
    │              ↓
    │          是：背景  否：前景
    │
    └── 否 ──→ 替换权重最小的分布
                ↓
            设置新参数
                ↓
            标记为前景
```

---

## KNN实现详解

### 1. 核心数据结构

#### KNNPixelModel类（单个像素）

```python
class KNNPixelModel:
    def __init__(self, N=20, K=2):
        self.N = N                      # 样本集大小
        self.K = K                      # K近邻数量
        self.samples = deque(maxlen=N)  # 样本队列
```

**为什么使用deque？**
- 自动维护固定大小
- 高效的添加和删除操作
- FIFO（先进先出）特性

### 2. 距离计算

```python
# 计算与所有样本的距离
distances = []
for sample in samples:
    dist = abs(value - sample)
    distances.append(dist)

# 排序
distances.sort()

# 取前K个
k_nearest = distances[:K]
```

**欧氏距离**（灰度图）:
```
dist = |value - sample|
```

**彩色图像**:
```
dist = sqrt((R1-R2)² + (G1-G2)² + (B1-B2)²)
```

### 3. 背景判断

```python
# 计算K近邻的平均距离
avg_distance = mean(k_nearest_distances)

# 判断
if avg_distance < threshold:
    is_background = True
else:
    is_background = False
```

**阈值选择**:
- 灰度图：10-30
- 彩色图：20-50
- 根据噪声水平调整

### 4. 样本更新

```python
if is_background:
    # 随机更新策略
    if random() < update_prob:
        samples.append(value)  # 自动替换最老的样本
```

**保守更新策略**:
- update_prob通常为0.05（5%）
- 平均每20帧更新一次
- 避免前景污染背景

### 5. 完整流程图

```
新像素值 X_t
    ↓
初始化？ ─── 否 ──→ 计算与所有样本的距离
    │                  ↓
    │              排序并取前K个
    │                  ↓
    │              计算平均距离
    │                  ↓
    │              距离 < 阈值？
    │                  ↓
    │              是：背景  否：前景
    │                  ↓
    │              背景？
    │                  ↓
    │              是 ──→ 随机更新样本
    │
    └── 是 ──→ 添加到样本集
                ↓
            样本数 >= N？
                ↓
            是：初始化完成
```

---

## 运行演示

### 1. 单独运行GMM

```bash
python gmm_from_scratch.py
```

**预期效果**:
- 窗口1: 原始视频
- 窗口2: 前景掩码
- 窗口3: 背景模型
- FPS: 约1-5（取决于分辨率）

### 2. 单独运行KNN

```bash
python knn_from_scratch.py
```

**预期效果**:
- 窗口1: 原始视频
- 窗口2: 前景掩码
- 窗口3: 背景模型
- FPS: 约1-5（取决于分辨率）

### 3. 对比演示

```bash
python compare_implementations.py
```

**选择算法**:
```
Choose algorithm to compare:
  1. GMM (Custom vs OpenCV MOG2)
  2. KNN (Custom vs OpenCV KNN)

Enter choice (1 or 2): 1
```

**预期效果**:
- 6个窗口的对比视图
- 实时性能统计
- 背景模型对比

---

## 性能分析

### 1. 时间复杂度

#### GMM
```
每个像素的操作:
- 匹配检测: O(K)
- 更新模型: O(K)
- 背景判断: O(K log K)

总复杂度: O(W × H × K log K)
```

典型值：
- W=320, H=240, K=3
- 操作数: 约230,000次

#### KNN
```
每个像素的操作:
- 距离计算: O(N)
- 排序: O(N log N)
- 更新样本: O(1)

总复杂度: O(W × H × N log N)
```

典型值：
- W=320, H=240, N=20
- 操作数: 约2,000,000次

### 2. 空间复杂度

#### GMM
```
每个像素存储:
- K个权重: K × 4 bytes
- K个均值: K × 4 bytes
- K个方差: K × 4 bytes

总内存: W × H × K × 12 bytes
```

示例（320×240，K=3）:
```
320 × 240 × 3 × 12 = 2.76 MB
```

#### KNN
```
每个像素存储:
- N个样本: N × 1 byte (灰度)

总内存: W × H × N bytes
```

示例（320×240，N=20）:
```
320 × 240 × 20 = 1.54 MB
```

### 3. 性能对比

| 指标 | 自实现GMM | OpenCV MOG2 | 自实现KNN | OpenCV KNN |
|------|-----------|-------------|-----------|------------|
| FPS (320×240) | 1-5 | 100-200 | 1-3 | 80-150 |
| 内存占用 | 中等 | 低 | 高 | 中等 |
| 准确性 | 好 | 好 | 好 | 好 |
| 代码行数 | ~150 | - | ~100 | - |

**为什么OpenCV快这么多？**
1. C++实现（vs Python）
2. SIMD优化（向量化）
3. 多线程并行
4. 内存访问优化
5. 编译器优化

---

## 学习要点

### 1. GMM关键概念

✓ **高斯混合模型**
- 每个像素用多个高斯分布建模
- 可以表示多模态背景

✓ **自适应学习**
- 权重反映出现频率
- 均值和方差自动调整

✓ **优先级排序**
- w/σ表示可靠性
- 选择最可靠的作为背景

### 2. KNN关键概念

✓ **非参数化**
- 不假设数据分布
- 直接存储样本

✓ **K近邻判断**
- 局部相似性
- 对异常值鲁棒

✓ **保守更新**
- 低概率更新
- 避免前景污染

### 3. 实现技巧

✓ **数值稳定性**
```python
# 避免除零
if var < 1e-6:
    var = 1e-6

# 避免溢出
exponent = min(exponent, 700)
```

✓ **效率优化**
```python
# 使用numpy向量化
distances = np.abs(samples - value)

# 避免重复计算
sqrt_var = np.sqrt(variances)
```

✓ **内存管理**
```python
# 使用deque限制大小
samples = deque(maxlen=N)

# 延迟初始化
if pixel_models is None:
    pixel_models = create_models()
```

### 4. 调试技巧

✓ **可视化中间结果**
```python
# 显示背景模型
background = get_background_model()
cv2.imshow('Background', background)

# 显示权重分布
plot_weights(pixel_models[100, 100])
```

✓ **打印统计信息**
```python
# 每100帧打印一次
if frame_count % 100 == 0:
    print(f"Avg weights: {np.mean(weights)}")
    print(f"Avg variances: {np.mean(variances)}")
```

✓ **参数敏感性测试**
```python
# 测试不同参数
for threshold in [2.0, 2.5, 3.0]:
    gmm = GMMBackgroundSubtractor(threshold=threshold)
    test_performance(gmm)
```

---

## 扩展练习

### 练习1: 添加阴影检测

在GMM中添加阴影检测：

```python
def detect_shadow(self, value, match_idx):
    """检测阴影"""
    ratio = value / self.means[match_idx]
    
    # 阴影：颜色方向相同，亮度降低
    if 0.5 < ratio < 1.0:
        return True  # 是阴影
    return False
```

### 练习2: 彩色图像支持

扩展到RGB图像：

```python
# 存储RGB均值和方差
self.means = np.zeros((K, 3))
self.variances = np.ones((K, 3)) * 100

# 计算马氏距离
diff = value - self.means[i]
distance = np.sqrt(np.sum((diff ** 2) / self.variances[i]))
```

### 练习3: 动态K值

实现自适应的高斯分布数量：

```python
def adjust_K(self):
    """动态调整K值"""
    # 如果所有分布都被使用，增加K
    if all(w > 0.01 for w in self.weights):
        if self.K < self.K_max:
            self.add_gaussian()
    
    # 如果有分布长期不用，减少K
    if any(w < 0.001 for w in self.weights):
        if self.K > self.K_min:
            self.remove_gaussian()
```

---

## 总结

通过从零实现GMM和KNN算法，我们深入理解了：

1. **GMM的核心**：高斯混合建模、自适应学习、优先级排序
2. **KNN的核心**：样本集维护、K近邻判断、保守更新
3. **性能权衡**：准确性vs速度、内存vs计算
4. **实现细节**：数值稳定性、效率优化、调试技巧

虽然自实现的算法比OpenCV慢很多，但这个过程帮助我们：
- 理解算法的每个细节
- 知道如何调整参数
- 能够根据需求定制算法
- 为学习更高级的算法打下基础

**下一步学习**:
- 研究OpenCV源码
- 学习SIMD优化
- 尝试GPU加速
- 探索深度学习方法
