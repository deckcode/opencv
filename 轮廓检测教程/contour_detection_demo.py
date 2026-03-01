"""
轮廓检测与信息统计教学Demo
============================

应用场景：
    轮廓检测用于识别和分析图像中物体的边界
    广泛应用于物体识别、形状分析、目标跟踪等
    
数据流分析：
    原始图像 → 预处理 → 边缘检测/二值化 → 轮廓检测 → 信息统计 → 应用

核心函数：
    cv2.findContours() - 查找轮廓
    cv2.drawContours() - 绘制轮廓
    cv2.contourArea() - 计算面积
    cv2.arcLength() - 计算周长
    cv2.approxPolyDP() - 多边形逼近
    cv2.boundingRect() - 外接矩形
    cv2.minAreaRect() - 最小外接矩形
    cv2.minEnclosingCircle() - 最小外接圆
    cv2.fitEllipse() - 拟合椭圆
    cv2.convexHull() - 凸包
    cv2.moments() - 图像矩

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

# 设置matplotlib支持中文显示
import platform
system = platform.system()
if system == 'Darwin':  # macOS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'STHeiti']
    CHINESE_FONT_PATH = '/System/Library/Fonts/PingFang.ttc'
elif system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
    CHINESE_FONT_PATH = 'C:/Windows/Fonts/simhei.ttf'
else:  # Linux
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Droid Sans Fallback', 'DejaVu Sans']
    CHINESE_FONT_PATH = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
plt.rcParams['axes.unicode_minus'] = False


def basic_contour_detection():
    """
    基础轮廓检测示例
    演示cv2.findContours()的基本用法
    """
    print("\n" + "="*70)
    print("基础轮廓检测示例")
    print("="*70)
    
    # 创建测试图像 - 多个形状
    img = np.zeros((400, 600), dtype=np.uint8)
    
    # 绘制不同形状
    cv2.rectangle(img, (50, 50), (150, 150), 255, -1)  # 矩形
    cv2.circle(img, (250, 100), 50, 255, -1)  # 圆形
    cv2.ellipse(img, (400, 100), (60, 40), 0, 0, 360, 255, -1)  # 椭圆
    
    # 三角形
    triangle = np.array([[100, 250], [50, 350], [150, 350]], np.int32)
    cv2.fillPoly(img, [triangle], 255)
    
    # 五边形
    pentagon = np.array([[250, 250], [220, 290], [240, 340], [260, 340], [280, 290]], np.int32)
    cv2.fillPoly(img, [pentagon], 255)
    
    # 不规则形状
    pts = np.array([[400, 250], [380, 280], [390, 320], [420, 340], [450, 320], [460, 280]], np.int32)
    cv2.fillPoly(img, [pts], 255)
    
    print("\n步骤1: 创建测试图像")
    print(f"  - 图像大小: {img.shape}")
    print(f"  - 包含6个不同形状")
    
    print("\n步骤2: 查找轮廓")
    # cv2.findContours()返回轮廓列表和层次结构
    # 参数说明:
    # - image: 输入图像（二值图像）
    # - mode: 轮廓检索模式
    # - method: 轮廓逼近方法
    contours, hierarchy = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"  - 检测到{len(contours)}个轮廓")
    
    print("\n步骤3: 分析每个轮廓")
    for i, contour in enumerate(contours):
        # 计算面积
        area = cv2.contourArea(contour)
        # 计算周长
        perimeter = cv2.arcLength(contour, True)
        # 轮廓点数
        num_points = len(contour)
        
        print(f"  轮廓{i+1}: 面积={area:.0f}, 周长={perimeter:.1f}, 点数={num_points}")
    
    # 可视化
    fig = plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像\n(6个形状)')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    # 绘制所有轮廓
    result1 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(result1, contours, -1, (0, 255, 0), 2)
    plt.imshow(cv2.cvtColor(result1, cv2.COLOR_BGR2RGB))
    plt.title(f'检测到的轮廓\n共{len(contours)}个')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    # 用不同颜色绘制每个轮廓
    result2 = np.zeros((*img.shape, 3), dtype=np.uint8)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), 
              (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    for i, contour in enumerate(contours):
        cv2.drawContours(result2, [contour], -1, colors[i % len(colors)], 2)
    plt.imshow(result2)
    plt.title('彩色轮廓\n(不同颜色区分)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('contour_basic.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'contour_basic.png'")


def contour_retrieval_modes():
    """
    轮廓检索模式对比
    演示不同检索模式的效果
    """
    print("\n" + "="*70)
    print("轮廓检索模式对比")
    print("="*70)
    
    # 创建嵌套形状
    img = np.zeros((300, 300), dtype=np.uint8)
    
    # 外层矩形
    cv2.rectangle(img, (50, 50), (250, 250), 255, -1)
    # 内层矩形（孔洞）
    cv2.rectangle(img, (100, 100), (200, 200), 0, -1)
    # 最内层矩形
    cv2.rectangle(img, (125, 125), (175, 175), 255, -1)
    
    print("\n测试图像: 三层嵌套矩形")
    
    # 不同检索模式
    modes = [
        (cv2.RETR_EXTERNAL, "RETR_EXTERNAL", "只检测最外层轮廓"),
        (cv2.RETR_LIST, "RETR_LIST", "检测所有轮廓，不建立层次关系"),
        (cv2.RETR_TREE, "RETR_TREE", "检测所有轮廓，建立完整层次树"),
        (cv2.RETR_CCOMP, "RETR_CCOMP", "检测所有轮廓，建立两层结构")
    ]
    
    results = []
    for mode, name, desc in modes:
        contours, hierarchy = cv2.findContours(img, mode, cv2.CHAIN_APPROX_SIMPLE)
        results.append((contours, hierarchy, name, desc))
        print(f"\n{name}:")
        print(f"  - 描述: {desc}")
        print(f"  - 检测到{len(contours)}个轮廓")
        if hierarchy is not None:
            print(f"  - 层次结构: {hierarchy.shape}")
    
    # 可视化
    fig = plt.figure(figsize=(16, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像\n(三层嵌套)')
    plt.axis('off')
    
    for i, (contours, hierarchy, name, desc) in enumerate(results, 2):
        plt.subplot(2, 3, i)
        result = np.zeros((*img.shape, 3), dtype=np.uint8)
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        for j, contour in enumerate(contours):
            cv2.drawContours(result, [contour], -1, colors[j % len(colors)], 2)
        plt.imshow(result)
        plt.title(f'{name}\n检测到{len(contours)}个轮廓')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('contour_retrieval_modes.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'contour_retrieval_modes.png'")


def contour_approximation():
    """
    轮廓逼近方法对比
    演示不同逼近方法的效果
    """
    print("\n" + "="*70)
    print("轮廓逼近方法对比")
    print("="*70)
    
    # 创建圆形
    img = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(img, (150, 150), 100, 255, -1)
    
    print("\n测试图像: 圆形")
    
    # 不同逼近方法
    methods = [
        (cv2.CHAIN_APPROX_NONE, "CHAIN_APPROX_NONE", "存储所有轮廓点"),
        (cv2.CHAIN_APPROX_SIMPLE, "CHAIN_APPROX_SIMPLE", "压缩水平、垂直和对角线段"),
        (cv2.CHAIN_APPROX_TC89_L1, "CHAIN_APPROX_TC89_L1", "Teh-Chin链逼近算法"),
        (cv2.CHAIN_APPROX_TC89_KCOS, "CHAIN_APPROX_TC89_KCOS", "Teh-Chin链逼近算法")
    ]
    
    results = []
    for method, name, desc in methods:
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, method)
        if contours:
            contour = contours[0]
            results.append((contour, name, desc))
            print(f"\n{name}:")
            print(f"  - 描述: {desc}")
            print(f"  - 轮廓点数: {len(contour)}")
    
    # 可视化
    fig = plt.figure(figsize=(16, 8))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像\n(圆形)')
    plt.axis('off')
    
    for i, (contour, name, desc) in enumerate(results, 2):
        plt.subplot(2, 3, i)
        result = np.zeros((*img.shape, 3), dtype=np.uint8)
        cv2.drawContours(result, [contour], -1, (0, 255, 0), 2)
        # 标记轮廓点
        for point in contour:
            cv2.circle(result, tuple(point[0]), 2, (255, 0, 0), -1)
        plt.imshow(result)
        plt.title(f'{name}\n点数: {len(contour)}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('contour_approximation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'contour_approximation.png'")


def contour_properties():
    """
    轮廓属性计算
    演示各种轮廓属性的计算方法
    """
    print("\n" + "="*70)
    print("轮廓属性计算")
    print("="*70)
    
    # 创建测试形状
    img = np.zeros((400, 600), dtype=np.uint8)
    
    # 矩形
    cv2.rectangle(img, (50, 50), (200, 150), 255, -1)
    # 圆形
    cv2.circle(img, (400, 100), 60, 255, -1)
    # 不规则形状
    pts = np.array([[100, 250], [50, 350], [150, 380], [200, 320], [180, 250]], np.int32)
    cv2.fillPoly(img, [pts], 255)
    
    print("\n步骤1: 查找轮廓")
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  - 检测到{len(contours)}个轮廓")
    
    print("\n步骤2: 计算轮廓属性")
    
    result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    for i, contour in enumerate(contours):
        print(f"\n  === 轮廓{i+1} ===")
        
        # 1. 面积
        area = cv2.contourArea(contour)
        print(f"  面积: {area:.0f}")
        
        # 2. 周长
        perimeter = cv2.arcLength(contour, True)
        print(f"  周长: {perimeter:.1f}")
        
        # 3. 外接矩形
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
        print(f"  外接矩形: x={x}, y={y}, w={w}, h={h}")
        
        # 4. 最小外接矩形
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        cv2.drawContours(result, [box], 0, (255, 0, 0), 2)
        print(f"  最小外接矩形: 中心={rect[0]}, 大小={rect[1]}, 角度={rect[2]:.1f}°")
        
        # 5. 最小外接圆
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        cv2.circle(result, (int(cx), int(cy)), int(radius), (0, 0, 255), 2)
        print(f"  最小外接圆: 中心=({cx:.0f}, {cy:.0f}), 半径={radius:.1f}")
        
        # 6. 拟合椭圆（需要至少5个点）
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            cv2.ellipse(result, ellipse, (255, 255, 0), 2)
            print(f"  拟合椭圆: 中心={ellipse[0]}, 轴长={ellipse[1]}, 角度={ellipse[2]:.1f}°")
        
        # 7. 凸包
        hull = cv2.convexHull(contour)
        cv2.drawContours(result, [hull], 0, (255, 0, 255), 2)
        hull_area = cv2.contourArea(hull)
        print(f"  凸包面积: {hull_area:.0f}")
        
        # 8. 凸性检测
        is_convex = cv2.isContourConvex(contour)
        print(f"  是否凸形: {is_convex}")
        
        # 9. 形状因子
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            print(f"  圆形度: {circularity:.3f} (1.0=完美圆形)")
        
        # 10. 图像矩
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            cv2.circle(result, (cx, cy), 5, (0, 255, 255), -1)
            print(f"  质心: ({cx}, {cy})")
    
    # 可视化
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title('轮廓属性可视化\n绿:外接矩形 蓝:最小矩形 红:外接圆\n黄:拟合椭圆 紫:凸包 青:质心')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('contour_properties.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'contour_properties.png'")


def shape_matching():
    """
    形状匹配
    使用轮廓匹配识别相似形状
    """
    print("\n" + "="*70)
    print("形状匹配")
    print("="*70)
    
    # 创建模板形状（五角星）
    template = np.zeros((200, 200), dtype=np.uint8)
    pts = np.array([
        [100, 20], [120, 80], [180, 80], [130, 120],
        [150, 180], [100, 140], [50, 180], [70, 120],
        [20, 80], [80, 80]
    ], np.int32)
    cv2.fillPoly(template, [pts], 255)
    
    # 创建测试图像（包含不同形状）
    test_img = np.zeros((400, 600), dtype=np.uint8)
    
    # 五角星（相似）
    pts1 = pts.copy() + [50, 50]
    cv2.fillPoly(test_img, [pts1], 255)
    
    # 旋转的五角星
    M = cv2.getRotationMatrix2D((100, 100), 45, 1.0)
    pts2 = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2).astype(np.int32) + [250, 50]
    cv2.fillPoly(test_img, [pts2], 255)
    
    # 缩放的五角星
    pts3 = (pts * 0.7).astype(np.int32) + [450, 80]
    cv2.fillPoly(test_img, [pts3], 255)
    
    # 圆形（不相似）
    cv2.circle(test_img, (150, 300), 50, 255, -1)
    
    # 矩形（不相似）
    cv2.rectangle(test_img, (300, 250), (400, 350), 255, -1)
    
    print("\n步骤1: 提取模板轮廓")
    template_contours, _ = cv2.findContours(template, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    template_contour = template_contours[0]
    print(f"  - 模板轮廓点数: {len(template_contour)}")
    
    print("\n步骤2: 提取测试图像轮廓")
    test_contours, _ = cv2.findContours(test_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  - 检测到{len(test_contours)}个轮廓")
    
    print("\n步骤3: 形状匹配")
    # cv2.matchShapes()计算形状相似度
    # 返回值越小，形状越相似
    matches = []
    for i, contour in enumerate(test_contours):
        similarity = cv2.matchShapes(template_contour, contour, cv2.CONTOURS_MATCH_I1, 0)
        matches.append((i, similarity))
        print(f"  轮廓{i+1}: 相似度={similarity:.4f}")
    
    # 按相似度排序
    matches.sort(key=lambda x: x[1])
    
    print("\n匹配结果（按相似度排序）:")
    for i, (idx, sim) in enumerate(matches, 1):
        status = "匹配" if sim < 0.1 else "不匹配"
        print(f"  {i}. 轮廓{idx+1}: {sim:.4f} - {status}")
    
    # 可视化
    fig = plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(template, cmap='gray')
    plt.title('模板形状\n(五角星)')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(test_img, cmap='gray')
    plt.title('测试图像\n(5个形状)')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    # 标记匹配结果
    result = cv2.cvtColor(test_img, cv2.COLOR_GRAY2BGR)
    for idx, similarity in matches:
        if similarity < 0.1:  # 相似度阈值
            color = (0, 255, 0)  # 绿色 - 匹配
        else:
            color = (0, 0, 255)  # 红色 - 不匹配
        cv2.drawContours(result, test_contours, idx, color, 3)
    
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title('匹配结果\n绿色:匹配 红色:不匹配')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('shape_matching.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'shape_matching.png'")


def polygon_approximation():
    """
    多边形逼近
    使用Douglas-Peucker算法简化轮廓
    """
    print("\n" + "="*70)
    print("多边形逼近")
    print("="*70)
    
    # 创建圆形
    img = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(img, (200, 200), 150, 255, -1)
    
    print("\n步骤1: 提取轮廓")
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = contours[0]
    print(f"  - 原始轮廓点数: {len(contour)}")
    
    print("\n步骤2: 不同精度的多边形逼近")
    # epsilon参数控制逼近精度
    # epsilon = 逼近精度 = 原始轮廓周长的百分比
    perimeter = cv2.arcLength(contour, True)
    
    epsilons = [0.001, 0.01, 0.02, 0.05]
    approxs = []
    
    for eps in epsilons:
        epsilon = eps * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        approxs.append(approx)
        print(f"  epsilon={eps:.3f} ({epsilon:.1f}): {len(approx)}个顶点")
    
    # 可视化
    fig = plt.figure(figsize=(16, 8))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title(f'原始图像\n轮廓点数: {len(contour)}')
    plt.axis('off')
    
    for i, (eps, approx) in enumerate(zip(epsilons, approxs), 2):
        plt.subplot(2, 3, i)
        result = np.zeros((*img.shape, 3), dtype=np.uint8)
        cv2.drawContours(result, [approx], -1, (0, 255, 0), 2)
        # 标记顶点
        for point in approx:
            cv2.circle(result, tuple(point[0]), 5, (255, 0, 0), -1)
        plt.imshow(result)
        plt.title(f'epsilon={eps:.3f}\n{len(approx)}个顶点')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('polygon_approximation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'polygon_approximation.png'")


def shape_recognition():
    """
    形状识别
    根据轮廓特征识别基本几何形状
    """
    print("\n" + "="*70)
    print("形状识别")
    print("="*70)
    
    # 创建不同形状
    img = np.zeros((400, 600), dtype=np.uint8)
    
    # 三角形
    triangle = np.array([[100, 50], [50, 150], [150, 150]], np.int32)
    cv2.fillPoly(img, [triangle], 255)
    
    # 矩形
    cv2.rectangle(img, (200, 50), (350, 150), 255, -1)
    
    # 五边形
    pentagon = np.array([[450, 50], [420, 90], [440, 140], [460, 140], [480, 90]], np.int32)
    cv2.fillPoly(img, [pentagon], 255)
    
    # 圆形
    cv2.circle(img, (100, 300), 50, 255, -1)
    
    # 椭圆
    cv2.ellipse(img, (275, 300), (70, 40), 0, 0, 360, 255, -1)
    
    # 六边形
    hexagon = np.array([[450, 250], [420, 280], [420, 320], [450, 350], [480, 320], [480, 280]], np.int32)
    cv2.fillPoly(img, [hexagon], 255)
    
    print("\n步骤1: 查找轮廓")
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  - 检测到{len(contours)}个轮廓")
    
    print("\n步骤2: 识别形状")
    
    def recognize_shape(contour):
        """识别形状"""
        # 计算周长
        perimeter = cv2.arcLength(contour, True)
        # 多边形逼近
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        vertices = len(approx)
        
        # 计算面积和圆形度
        area = cv2.contourArea(contour)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        # 根据顶点数和圆形度判断形状
        if vertices == 3:
            return "三角形", vertices
        elif vertices == 4:
            # 检查是否为正方形
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = float(w) / h if h > 0 else 0
            if 0.95 <= aspect_ratio <= 1.05:
                return "正方形", vertices
            else:
                return "矩形", vertices
        elif vertices == 5:
            return "五边形", vertices
        elif vertices == 6:
            return "六边形", vertices
        elif circularity > 0.85:
            # 检查是否为椭圆
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                (w, h) = ellipse[1]
                aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
                if aspect_ratio > 1.5:
                    return "椭圆", vertices
            return "圆形", vertices
        else:
            return f"{vertices}边形", vertices
    
    result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    for i, contour in enumerate(contours):
        shape_name, vertices = recognize_shape(contour)
        
        # 计算质心
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            
            # 绘制轮廓
            cv2.drawContours(result, [contour], -1, (0, 255, 0), 2)
            
            # 标注形状名称
            cv2.putText(result, shape_name, (cx-40, cy), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            print(f"  轮廓{i+1}: {shape_name} (顶点数: {vertices})")
    
    # 可视化
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像\n(6种形状)')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title('形状识别结果')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('shape_recognition.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'shape_recognition.png'")


def main():
    """
    主函数：运行所有示例
    """
    print("=" * 70)
    print("轮廓检测与信息统计教学Demo")
    print("=" * 70)
    print("\n轮廓检测是计算机视觉中的核心技术")
    print("主要应用:")
    print("  1. 物体识别与分类")
    print("  2. 形状分析与匹配")
    print("  3. 目标跟踪")
    print("  4. 质量检测")
    print("  5. 图像分割")
    
    # 1. 基础轮廓检测
    basic_contour_detection()
    
    # 2. 轮廓检索模式
    contour_retrieval_modes()
    
    # 3. 轮廓逼近方法
    contour_approximation()
    
    # 4. 轮廓属性计算
    contour_properties()
    
    # 5. 形状匹配
    shape_matching()
    
    # 6. 多边形逼近
    polygon_approximation()
    
    # 7. 形状识别
    shape_recognition()
    
    print("\n" + "=" * 70)
    print("Demo运行完成！所有结果图已保存。")
    print("=" * 70)
    print("\n关键要点:")
    print("  1. cv2.findContours()是轮廓检测的核心函数")
    print("  2. 不同检索模式适用于不同的层次结构")
    print("  3. 轮廓逼近可以减少数据量")
    print("  4. 丰富的轮廓属性可用于形状分析")
    print("  5. 形状匹配可用于物体识别")


if __name__ == "__main__":
    main()
