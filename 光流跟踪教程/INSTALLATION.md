# 光流跟踪教程 - 安装指南

## 问题说明

如果运行时遇到以下错误：
```
AttributeError: module 'cv2' has no attribute 'optflow'
```

这是因为 `cv2.optflow` 模块只在 `opencv-contrib-python` 中提供，标准的 `opencv-python` 不包含此模块。

## 解决方案

### 方案1：安装完整版OpenCV（推荐）

这将启用所有功能，包括DualTVL1算法：

```bash
# 1. 卸载标准版OpenCV
pip uninstall opencv-python

# 2. 安装contrib版本
pip install opencv-contrib-python

# 3. 验证安装
python -c "import cv2; print('OpenCV version:', cv2.__version__); print('Has optflow:', hasattr(cv2, 'optflow'))"
```

### 方案2：仅使用Farneback算法

如果不需要DualTVL1算法，可以继续使用标准版 `opencv-python`。程序会自动检测并禁用DualTVL1相关功能。

```bash
pip install opencv-python numpy matplotlib
```

## 功能对比

| 功能 | opencv-python | opencv-contrib-python |
|------|---------------|----------------------|
| Farneback光流 | ✅ | ✅ |
| DualTVL1光流 | ❌ | ✅ |
| 算法对比 | ❌ | ✅ |
| 实时摄像头（Farneback） | ✅ | ✅ |
| 实时摄像头（切换算法） | ❌ | ✅ |

## 注意事项

1. **不能同时安装**：`opencv-python` 和 `opencv-contrib-python` 不能同时安装，会产生冲突。

2. **版本匹配**：确保安装的版本一致：
   ```bash
   pip install opencv-contrib-python==4.10.0.84
   ```

3. **虚拟环境**：建议在虚拟环境中安装，避免影响其他项目：
   ```bash
   python -m venv venv
   source venv/bin/activate  # macOS/Linux
   # 或
   venv\Scripts\activate  # Windows
   
   pip install opencv-contrib-python numpy matplotlib
   ```

## 验证安装

运行以下命令验证安装是否成功：

```bash
python -c "import cv2; print('Version:', cv2.__version__); print('Has optflow:', hasattr(cv2, 'optflow'))"
```

期望输出：
```
Version: 4.10.0.84
Has optflow: True
```

## 运行教程

安装完成后，运行教程：

```bash
cd 光流跟踪教程
python dense_optical_flow_demo.py
```

选择菜单选项：
- 选项 1: Farneback光流（总是可用）
- 选项 2: DualTVL1光流（需要opencv-contrib-python）
- 选项 3: 算法对比（需要opencv-contrib-python）
- 选项 4: 运动分析（总是可用）
- 选项 5: 实时摄像头（Farneback总是可用，切换算法需要opencv-contrib-python）

## 常见问题

### Q: 为什么不默认使用opencv-contrib-python？

A: `opencv-contrib-python` 包含更多模块，体积更大（约200MB vs 90MB）。如果只需要基础功能，标准版就够用。

### Q: 已经安装了opencv-python，如何切换？

A: 先卸载再安装：
```bash
pip uninstall opencv-python
pip install opencv-contrib-python
```

### Q: 可以只安装optflow模块吗？

A: 不可以。optflow是opencv-contrib的一部分，必须安装完整的opencv-contrib-python包。

### Q: 安装后还是报错？

A: 尝试以下步骤：
1. 完全卸载所有OpenCV相关包：
   ```bash
   pip uninstall opencv-python opencv-contrib-python opencv-python-headless
   ```
2. 清理缓存：
   ```bash
   pip cache purge
   ```
3. 重新安装：
   ```bash
   pip install opencv-contrib-python
   ```
4. 重启Python解释器或IDE

## 获取帮助

如果仍有问题，请检查：
1. Python版本（推荐3.8+）
2. pip版本（推荐最新版）
3. 操作系统兼容性
4. 虚拟环境配置

更多信息请参考：
- [OpenCV官方文档](https://docs.opencv.org/)
- [opencv-contrib-python PyPI页面](https://pypi.org/project/opencv-contrib-python/)
