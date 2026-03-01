# 摄像头运动检测使用指南

## 快速开始

### 1. 安装依赖

```bash
pip install opencv-python numpy
```

### 2. 运行程序

#### 方式一：简单版本（推荐新手）

```bash
python simple_camera_motion.py
```

**特点**:
- 代码简单，易于理解
- 使用MOG2背景差分
- 自动检测并标记运动物体
- 实时显示运动掩码

**操作**:
- 按 `q` 退出
- 按 `s` 保存截图

#### 方式二：完整版本（功能丰富）

```bash
python realtime_motion_detection.py
```

**特点**:
- 4种检测算法可选
- 可调节灵敏度
- 详细的统计信息
- 运动物体计数
- 帮助信息显示

**操作**:
- `q` 或 `ESC`: 退出程序
- `1-4`: 切换检测方法
- `+/-`: 调整灵敏度
- `s`: 保存当前帧
- `r`: 重置背景模型
- `h`: 显示/隐藏帮助

---

## Mac摄像头权限设置

### 问题现象

运行程序时出现：
```
错误: 无法打开摄像头
```

### 解决方案

#### 方法1: 系统偏好设置

1. 打开"系统偏好设置"（System Preferences）
2. 点击"安全性与隐私"（Security & Privacy）
3. 选择"隐私"（Privacy）标签
4. 在左侧列表中选择"摄像头"（Camera）
5. 勾选你使用的应用程序：
   - 终端（Terminal）
   - VS Code
   - PyCharm
   - iTerm2
   等

6. 如果列表中没有你的应用，点击左下角的锁图标解锁，然后点击"+"添加

#### 方法2: 命令行授权（macOS Catalina及以上）

```bash
# 重置摄像头权限
tccutil reset Camera

# 然后重新运行程序，系统会弹出权限请求
```

#### 方法3: 检查摄像头是否被占用

```bash
# 查看正在使用摄像头的进程
lsof | grep "AppleCamera"

# 或者
sudo lsof | grep "VDC"
```

如果有其他程序在使用摄像头，需要先关闭那些程序。

---

## 常见问题

### Q1: 摄像头打不开

**可能原因**:
1. 权限未授予
2. 摄像头被其他程序占用
3. 摄像头硬件问题

**解决方案**:
```python
# 尝试不同的摄像头索引
cap = cv2.VideoCapture(0)  # 默认摄像头
# 如果不行，尝试
cap = cv2.VideoCapture(1)  # 第二个摄像头
```

**检查摄像头**:
```python
import cv2

# 测试摄像头
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"摄像头 {i} 可用")
        cap.release()
    else:
        print(f"摄像头 {i} 不可用")
```

### Q2: 检测效果不好

**问题**: 检测不到运动或误检太多

**解决方案**:

1. **调整灵敏度**（完整版本）
   - 按 `+` 增加灵敏度（降低阈值）
   - 按 `-` 降低灵敏度（提高阈值）

2. **修改参数**（代码中）
   ```python
   # 调整二值化阈值
   self.threshold = 30  # 默认值，可以调整为20-50
   
   # 调整最小面积
   self.min_area = 500  # 增大可以过滤更多噪声
   
   # 调整最大面积
   self.max_area = 50000  # 避免检测整个画面
   ```

3. **切换检测方法**
   - 方法1（相邻帧差分）: 快速但可能有空洞
   - 方法2（三帧差分）: 更准确但有延迟
   - 方法3（MOG2）: 推荐，自适应背景
   - 方法4（KNN）: 另一种自适应方法

### Q3: 帧率太低

**问题**: 画面卡顿，FPS很低

**解决方案**:

1. **降低分辨率**
   ```python
   cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)   # 从640降到320
   cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)  # 从480降到240
   ```

2. **使用更简单的方法**
   - 切换到相邻帧差分法（按 `1`）
   - 减少形态学操作

3. **优化代码**
   ```python
   # 减少形态学迭代次数
   mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)  # 从2改为1
   ```

### Q4: 光照变化影响大

**问题**: 光线变化时误检很多

**解决方案**:

1. **使用自适应背景**（MOG2或KNN）
   - 按 `3` 切换到MOG2
   - 按 `r` 重置背景模型

2. **调整背景学习率**
   ```python
   bg_subtractor = cv2.createBackgroundSubtractorMOG2(
       history=500,      # 增加历史帧数
       varThreshold=16,  # 调整方差阈值
       detectShadows=True
   )
   ```

3. **预处理增强**
   ```python
   # 添加直方图均衡化
   gray = cv2.equalizeHist(gray)
   ```

### Q5: 阴影被误检为运动

**问题**: 阴影也被标记为运动物体

**解决方案**:

1. **启用阴影检测**（已默认启用）
   ```python
   bg_subtractor = cv2.createBackgroundSubtractorMOG2(
       detectShadows=True  # 检测阴影
   )
   
   # 去除阴影（阴影值为127）
   _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
   ```

2. **调整阴影阈值**
   ```python
   bg_subtractor.setShadowThreshold(0.5)  # 默认0.5，可调整
   ```

---

## 性能优化建议

### 1. 分辨率优化

```python
# 低分辨率（高性能）
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

# 中分辨率（平衡）
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# 高分辨率（高质量）
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
```

### 2. 帧率优化

```python
# 降低帧率
cap.set(cv2.CAP_PROP_FPS, 15)  # 从30降到15

# 或者跳帧处理
frame_count = 0
if frame_count % 2 == 0:  # 每2帧处理一次
    # 处理帧
    pass
frame_count += 1
```

### 3. 算法优化

```python
# 使用更小的形态学核
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # 从(5,5)改为(3,3)

# 减少迭代次数
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
```

---

## 应用场景示例

### 1. 家庭安防监控

```python
# 检测到运动时发送通知
if len(motion_objects) > 0:
    # 保存图像
    cv2.imwrite(f'alert_{timestamp}.jpg', frame)
    # 发送通知（需要额外的库）
    send_notification("检测到运动！")
```

### 2. 宠物活动监控

```python
# 记录宠物活动时间
if len(motion_objects) > 0:
    activity_log.append({
        'time': datetime.now(),
        'motion_count': len(motion_objects)
    })
```

### 3. 办公室人员统计

```python
# 统计进出人数
if person_crosses_line(motion_objects, detection_line):
    person_count += 1
```

### 4. 运动分析

```python
# 记录运动轨迹
for obj in motion_objects:
    trajectory.append(obj['center'])
    
# 分析运动模式
analyze_movement_pattern(trajectory)
```

---

## 进阶功能

### 1. 添加运动轨迹

```python
# 存储轨迹
trajectories = {}

# 更新轨迹
for obj in motion_objects:
    obj_id = match_object(obj, trajectories)
    if obj_id:
        trajectories[obj_id].append(obj['center'])
    else:
        trajectories[new_id] = [obj['center']]

# 绘制轨迹
for trajectory in trajectories.values():
    for i in range(1, len(trajectory)):
        cv2.line(frame, trajectory[i-1], trajectory[i], (255, 0, 0), 2)
```

### 2. 添加运动方向检测

```python
# 计算运动方向
if len(trajectory) >= 2:
    dx = trajectory[-1][0] - trajectory[-2][0]
    dy = trajectory[-1][1] - trajectory[-2][1]
    angle = np.arctan2(dy, dx) * 180 / np.pi
    
    # 绘制方向箭头
    cv2.arrowedLine(frame, trajectory[-2], trajectory[-1], (0, 255, 255), 2)
```

### 3. 添加速度估计

```python
# 计算速度
if len(trajectory) >= 2:
    distance = np.linalg.norm(
        np.array(trajectory[-1]) - np.array(trajectory[-2])
    )
    speed = distance * fps  # 像素/秒
```

---

## 故障排除

### 检查清单

- [ ] 已安装opencv-python
- [ ] 已授予摄像头权限
- [ ] 摄像头未被其他程序占用
- [ ] Python版本 >= 3.6
- [ ] 尝试了不同的摄像头索引
- [ ] 检查了系统日志

### 获取帮助

如果问题仍未解决，可以：

1. 查看OpenCV文档: https://docs.opencv.org/
2. 检查系统日志
3. 尝试最简单的测试代码

**最简测试代码**:
```python
import cv2

cap = cv2.VideoCapture(0)
print(f"摄像头打开: {cap.isOpened()}")

if cap.isOpened():
    ret, frame = cap.read()
    print(f"读取帧: {ret}")
    if ret:
        cv2.imshow('Test', frame)
        cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()
```

---

## 总结

实时摄像头运动检测是一个实用的计算机视觉应用，通过本教程你可以：

1. 快速搭建运动检测系统
2. 理解不同检测算法的特点
3. 根据场景调整参数
4. 解决常见问题
5. 扩展更多功能

祝你使用愉快！
