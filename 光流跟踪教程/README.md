# 稠密光流法跟踪教程

## 目录
1. [光流法基础理论](#光流法基础理论)
2. [稠密光流算法](#稠密光流算法)
3. [代码示例](#代码示例)
4. [应用场景](#应用场景)
5. [参数调优](#参数调优)
6. [常见问题](#常见问题)

---

## 光流法基础理论

### 什么是光流？

光流（Optical Flow）是空间运动物体在观察成像平面上的像素运动的瞬时速度。光流法通过检测图像像素的变化来估计物体的运动。

### 基本假设

光流计算基于以下假设：

1. **亮度恒定假设**：同一点在不同帧之间的亮度保持不变
   ```
   I(x, y, t) = I(x+dx, y+dy, t+dt)
   ```

2. **小运动假设**：相邻帧之间的运动很小

3. **空间一致性假设**：相邻像素具有相似的运动

### 光流约束方程

通过泰勒展开和一阶近似，得到光流约束方程：

```
Ix·u + Iy·v + It = 0
```

其中：
- `Ix, Iy` 是图像在x、y方向的空间梯度
- `It` 是图像的时间梯度
- `(u, v)` 是光流向量（待求）

这是一个欠定方程（1个方程，2个未知数），需要额外约束来求解。

---

## 稠密光流 vs 稀疏光流

### 核心区别

| 特性 | 稠密光流 | 稀疏光流 |
|------|---------|---------|
| 计算范围 | 所有像素 | 特征点 |
| 计算量 | 大（50-100ms） | 小（2-5ms） |
| 数据量 | ~300K向量 | ~100向量 |
| 内存占用 | 高（~2MB） | 低（~1KB） |
| 信息量 | 完整运动场 | 局部运动 |
| 实时性 | 中等 | 高 |
| 应用场景 | 视频压缩、稳定、插帧 | 目标跟踪、SLAM、AR |
| 代表算法 | Farneback, DualTVL1 | Lucas-Kanade, KLT |

**详细对比**：参见 [DENSE_VS_SPARSE.md](./DENSE_VS_SPARSE.md)

### 稠密光流算法

### 1. Farneback算法

**原理**：基于多项式展开的方法

**核心思想**：
- 用二次多项式近似图像邻域
- 通过多项式系数估计位移
- 使用金字塔结构处理大位移

**优点**：
- 计算速度快
- 适合实时应用
- 对噪声有一定鲁棒性

**缺点**：
- 精度相对较低
- 对大位移处理有限

**参数说明**：
```python
flow = cv2.calcOpticalFlowFarneback(
    prev,           # 前一帧（灰度图）
    next,           # 当前帧（灰度图）
    None,           # 输出光流（可选）
    pyr_scale=0.5,  # 金字塔缩放比例（0.5表示每层缩小一半）
    levels=3,       # 金字塔层数（越多处理越大的位移）
    winsize=15,     # 窗口大小（越大越平滑但细节越少）
    iterations=3,   # 每层迭代次数
    poly_n=5,       # 多项式展开的邻域大小（5或7）
    poly_sigma=1.2, # 高斯标准差（用于平滑）
    flags=0         # 标志位
)
```

### 2. DualTVL1算法

**原理**：基于变分法（Total Variation L1）

**核心思想**：
- 将光流估计转化为能量最小化问题
- 使用Total Variation正则化保持边缘
- L1范数提高对异常值的鲁棒性

**优点**：
- 精度高
- 能处理大位移
- 对遮挡和光照变化鲁棒

**缺点**：
- 计算速度慢
- 参数调节复杂

**使用方法**：
```python
optical_flow = cv2.optflow.DualTVL1OpticalFlow_create()
flow = optical_flow.calc(prev, next, None)
```

---

## 稀疏光流算法

### Lucas-Kanade (LK) 算法

**原理**：假设局部窗口内所有像素运动相同

**核心假设**：
1. 亮度恒定：同一点在不同帧的亮度不变
2. 小运动：相邻帧之间位移很小
3. 空间一致性：邻域内像素运动相同

**求解方法**：
在局部窗口内建立最小二乘问题：
```
[Σ Ix²    Σ IxIy] [u]   [-Σ IxIt]
[Σ IxIy   Σ Iy² ] [v] = [-Σ IyIt]
```

**优点**：
- 计算速度快（比稠密光流快10-50倍）
- 内存占用小（减少1000倍以上）
- 适合实时应用

**缺点**：
- 只提供稀疏信息
- 需要预先检测特征点
- 对特征点质量敏感

**使用方法**：
```python
# 1. 检测特征点（Shi-Tomasi角点）
feature_params = dict(
    maxCorners=100,
    qualityLevel=0.3,
    minDistance=7,
    blockSize=7
)
p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)

# 2. 计算光流
lk_params = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)
p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, new_gray, p0, None, **lk_params)

# 3. 选择成功跟踪的点
good_new = p1[st == 1]
good_old = p0[st == 1]
```

**应用场景**：
- 目标跟踪
- 相机姿态估计（SLAM）
- 手势识别
- 人脸跟踪
- 增强现实（AR）

---

## 代码示例

### 基本使用

```python
import cv2
import numpy as np

# 读取两帧
frame1 = cv2.imread('frame1.jpg')
frame2 = cv2.imread('frame2.jpg')

# 转换为灰度图
gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

# 计算Farneback光流
flow = cv2.calcOpticalFlowFarneback(
    gray1, gray2, None,
    pyr_scale=0.5, levels=3, winsize=15,
    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
)

# 计算运动幅度和方向
magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
```

### HSV可视化

```python
def visualize_flow_hsv(flow):
    """使用HSV颜色空间可视化光流"""
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = angle * 180 / np.pi / 2  # 色调表示方向
    hsv[..., 1] = 255                       # 饱和度固定
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)  # 亮度表示速度
    
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr
```

### 箭头可视化

```python
def visualize_flow_arrows(frame, flow, step=16):
    """使用箭头可视化光流"""
    h, w = frame.shape[:2]
    y, x = np.mgrid[step/2:h:step, step/2:w:step].astype(int)
    fx, fy = flow[y, x].T
    
    vis = frame.copy()
    for i in range(len(y)):
        for j in range(len(x)):
            pt1 = (x[j], y[i])
            pt2 = (int(x[j] + fx[i, j]), int(y[i] + fy[i, j]))
            cv2.arrowedLine(vis, pt1, pt2, (0, 255, 0), 2, tipLength=0.3)
    
    return vis
```

### 实时摄像头演示

```python
cap = cv2.VideoCapture(0)
ret, prev_frame = cap.read()
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 计算光流
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    
    # 可视化
    flow_vis = visualize_flow_hsv(flow)
    cv2.imshow('Optical Flow', flow_vis)
    
    prev_gray = gray
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 应用场景

### 1. 运动分析

- 体育运动分析
- 人体姿态估计
- 交通流量监测

```python
# 计算运动统计
magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
avg_motion = np.mean(magnitude)
motion_direction = np.mean(angle)
```

### 2. 视频压缩（H.264/H.265）⭐

光流法在视频编码中用于运动补偿预测，大幅减少文件大小。

**核心原理**：
- 使用运动向量预测当前帧
- 只存储预测残差
- 压缩比可达5-50倍

**详细说明**：参见 [APPLICATIONS.md](./APPLICATIONS.md) 和 `video_compression_demo.py`

### 3. 视频稳定

- 估计相机运动
- 补偿抖动
- 平滑视频

### 4. 目标跟踪

- 运动物体检测
- 轨迹预测
- 行为识别

### 5. 视频插帧

- 运动补偿
- 帧间预测
- 减少冗余

### 6. 增强现实

- 相机姿态估计
- 场景理解
- 虚拟物体放置

---

## 参数调优

### Farneback参数调优指南

| 参数 | 推荐值 | 调优建议 |
|------|--------|---------|
| `pyr_scale` | 0.5 | 小位移用0.5，大位移用0.3-0.4 |
| `levels` | 3-5 | 大位移增加层数，但会增加计算量 |
| `winsize` | 13-21 | 大窗口更平滑，小窗口保留细节 |
| `iterations` | 3-5 | 增加迭代提高精度但增加计算量 |
| `poly_n` | 5或7 | 通常5就够用，7更精确但更慢 |
| `poly_sigma` | 1.1-1.5 | 控制平滑程度 |

### 不同场景的参数配置

**快速运动（体育、交通）**：
```python
flow = cv2.calcOpticalFlowFarneback(
    prev, next, None,
    pyr_scale=0.3,    # 更小的缩放比例
    levels=5,         # 更多层数
    winsize=21,       # 更大窗口
    iterations=5,
    poly_n=7,
    poly_sigma=1.5,
    flags=0
)
```

**细微运动（手势、面部）**：
```python
flow = cv2.calcOpticalFlowFarneback(
    prev, next, None,
    pyr_scale=0.5,
    levels=3,
    winsize=13,       # 较小窗口保留细节
    iterations=3,
    poly_n=5,
    poly_sigma=1.1,
    flags=0
)
```

**实时应用（性能优先）**：
```python
flow = cv2.calcOpticalFlowFarneback(
    prev, next, None,
    pyr_scale=0.5,
    levels=2,         # 减少层数
    winsize=13,
    iterations=2,     # 减少迭代
    poly_n=5,
    poly_sigma=1.2,
    flags=0
)
```

---

## 常见问题

### Q1: 光流计算结果不准确？

**可能原因**：
- 违反亮度恒定假设（光照变化）
- 运动过大（超出算法处理范围）
- 图像噪声过大

**解决方案**：
- 使用光照归一化预处理
- 增加金字塔层数处理大位移
- 使用高斯滤波降噪

### Q2: 计算速度太慢？

**优化方法**：
- 降低图像分辨率
- 减少金字塔层数
- 减少迭代次数
- 使用GPU加速（cv2.cuda模块）
- 选择Farneback而非DualTVL1

### Q3: 如何处理遮挡问题？

**方法**：
- 使用DualTVL1算法（对遮挡更鲁棒）
- 结合前向和后向光流检测遮挡
- 使用运动边界检测

### Q4: 实时摄像头光流抖动严重？

**解决方案**：
```python
# 使用时间平滑
alpha = 0.7
flow_smooth = alpha * flow_prev + (1 - alpha) * flow_current

# 或使用中值滤波
flow_filtered = cv2.medianBlur(flow, 5)
```

### Q5: 如何选择Farneback还是DualTVL1？

| 场景 | 推荐算法 | 原因 |
|------|---------|------|
| 实时应用 | Farneback | 速度快 |
| 高精度需求 | DualTVL1 | 精度高 |
| 大位移 | DualTVL1 | 处理能力强 |
| 光照变化 | DualTVL1 | 鲁棒性好 |
| 嵌入式设备 | Farneback | 计算量小 |

---

## 运行教程

### 安装依赖

基础版本（仅支持Farneback算法）：
```bash
pip install opencv-python numpy matplotlib
```

完整版本（支持所有算法，包括DualTVL1）：
```bash
# 如果已安装opencv-python，先卸载
pip uninstall opencv-python

# 安装opencv-contrib-python（包含额外模块）
pip install opencv-contrib-python numpy matplotlib
```

注意：`opencv-python` 和 `opencv-contrib-python` 不能同时安装，后者包含前者的所有功能。

### 运行演示

```bash
# 运行完整教程
python dense_optical_flow_demo.py

# 稠密光流选项：
# 1. Farneback光流演示
# 2. DualTVL1光流演示
# 3. 算法对比
# 4. 运动分析应用
# 5. 实时摄像头演示
# 6. 运行所有演示

# 运行稀疏光流教程
python sparse_optical_flow_demo.py

# 稀疏光流选项：
# 1. Lucas-Kanade基础演示
# 2. 目标跟踪演示
# 3. 稠密vs稀疏对比
# 4. 实时摄像头演示
# 5. 运行所有演示

# 运行视频压缩演示
python video_compression_demo.py
```

### 实时摄像头控制

**稠密光流**：
- 按 `q` 退出
- 按 `s` 切换可视化模式（HSV/箭头/幅度）
- 按 `a` 切换算法（Farneback/DualTVL1）

**稀疏光流**：
- 按 `q` 退出
- 按 `r` 重新检测特征点
- 按 `c` 清除轨迹

---

## 参考资料

1. **论文**：
   - Farnebäck, G. (2003). "Two-Frame Motion Estimation Based on Polynomial Expansion"
   - Zach, C., Pock, T., & Bischof, H. (2007). "A Duality Based Approach for Realtime TV-L1 Optical Flow"
   - Lucas, B. D., & Kanade, T. (1981). "An Iterative Image Registration Technique"
   - Shi, J., & Tomasi, C. (1994). "Good Features to Track"

2. **OpenCV文档**：
   - [Optical Flow](https://docs.opencv.org/master/d4/dee/tutorial_optical_flow.html)
   - [calcOpticalFlowFarneback](https://docs.opencv.org/master/dc/d6b/group__video__track.html#ga5d10ebbd59fe09c5f650289ec0ece5af)
   - [calcOpticalFlowPyrLK](https://docs.opencv.org/master/dc/d6b/group__video__track.html#ga473e4b886d0bcc6b65831eb88ed93323)

3. **相关教程**：
   - 稠密光流详解（dense_optical_flow_demo.py）
   - 稀疏光流详解（sparse_optical_flow_demo.py）
   - 稠密vs稀疏对比（DENSE_VS_SPARSE.md）
   - 视频压缩应用（video_compression_demo.py）
   - 应用场景详解（APPLICATIONS.md）
   - 运动检测与背景差分
   - 目标跟踪算法

---

## 总结

光流法是计算机视觉中的重要技术，能够提供运动信息。本教程涵盖了：

- ✅ 光流法基础理论
- ✅ 稠密光流算法（Farneback和DualTVL1）
- ✅ 稀疏光流算法（Lucas-Kanade）
- ✅ 稠密vs稀疏详细对比
- ✅ 多种可视化方法
- ✅ 实时摄像头应用
- ✅ 视频压缩应用详解
- ✅ 目标跟踪应用
- ✅ 参数调优指南
- ✅ 常见问题解决

通过本教程，你应该能够：
1. 理解光流法的基本原理和数学基础
2. 掌握稠密光流和稀疏光流的区别
3. 根据应用场景选择合适的算法
4. 使用OpenCV实现光流计算
5. 调优参数获得最佳效果
6. 开发实时光流应用
7. 理解光流在视频压缩中的应用

继续探索更多计算机视觉技术！
