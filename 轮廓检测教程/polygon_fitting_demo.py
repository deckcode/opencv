"""
轮廓外接多边形详解教学Demo
============================

深入讲解轮廓的多边形拟合和外接图形：
1. 多边形逼近原理（Douglas-Peucker算法）
2. 外接矩形（正矩形 vs 最小矩形）
3. 外接圆与拟合椭圆
4. 凸包与凸性缺陷
5. 实际应用案例

核心函数详解：
- cv2.approxPolyDP() - 多边形逼近
- cv2.boundingRect() - 外接矩形
- cv2.minAreaRect() - 最小外接矩形
- cv2.minEnclosingCircle() - 最小外接圆
- cv2.fitEllipse() - 拟合椭圆
- cv2.convexHull() - 凸包
- cv2.convexityDefects() - 凸性缺陷

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 设置matplotlib支持中文显示
import platform
system = platform.system()
if system == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC']
elif system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False


def douglas_peucker_demo():
    """
    Douglas-Peucker算法详解
    演示多边形逼近的工作原理
    """
    print("\n" + "="*70)
    print("Douglas-Peucker Algorithm Demo")
    print("="*70)
    
    print("\n算法原理:")
    print("  1. 连接轮廓的起点和终点")
    print("  2. 找到距离这条线最远的点")
    print("  3. 如果距离 > epsilon，保留该点并递归处理")
    print("  4. 如果距离 <= epsilon，丢弃中间所有点")
    
    # 创建不规则形状
    img = np.zeros((400, 400), dtype=np.uint8)
    
    # 绘制不规则多边形
    pts = np.array([
        [50, 200], [80, 150], [100, 120], [130, 100],
        [180, 90], [230, 100], [270, 130], [300, 170],
        [320, 220], [310, 270], [280, 310], [230, 330],
        [180, 340], [130, 330], [90, 300], [60, 260]
    ], np.int32)
    cv2.fillPoly(img, [pts], 255)
    
    print("\n步骤1: 提取轮廓")
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = contours[0]
    print(f"  - 原始轮廓点数: {len(contour)}")
    
    print("\n步骤2: 不同epsilon值的逼近效果")
    perimeter = cv2.arcLength(contour, True)
    print(f"  - 轮廓周长: {perimeter:.1f}")
    
    # 不同的epsilon值
    epsilon_ratios = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
    results = []
    
    for ratio in epsilon_ratios:
        epsilon = ratio * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        results.append({
            'ratio': ratio,
            'epsilon': epsilon,
            'approx': approx,
            'vertices': len(approx)
        })
        print(f"  epsilon={ratio:.3f} ({epsilon:.2f}px): {len(approx)}个顶点")
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 3, figure=fig)
    
    # 原始图像
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img, cmap='gray')
    ax0.set_title(f'Original Image\n{len(contour)} points')
    ax0.axis('off')
    
    # 原始轮廓
    ax1 = fig.add_subplot(gs[0, 1])
    vis1 = np.zeros((*img.shape, 3), dtype=np.uint8)
    cv2.drawContours(vis1, [contour], -1, (0, 255, 0), 2)
    for pt in contour[::10]:  # 每10个点标记一个
        cv2.circle(vis1, tuple(pt[0]), 3, (255, 0, 0), -1)
    ax1.imshow(vis1)
    ax1.set_title(f'Original Contour\n{len(contour)} points')
    ax1.axis('off')
    
    # 不同epsilon的结果
    for i, res in enumerate(results):
        ax = fig.add_subplot(gs[(i+2)//3, (i+2)%3])
        vis = np.zeros((*img.shape, 3), dtype=np.uint8)
        
        # 绘制逼近多边形
        cv2.drawContours(vis, [res['approx']], -1, (0, 255, 0), 2)
        
        # 标记顶点
        for pt in res['approx']:
            cv2.circle(vis, tuple(pt[0]), 5, (255, 0, 0), -1)
        
        # 绘制顶点连线
        for j in range(len(res['approx'])):
            pt1 = tuple(res['approx'][j][0])
            pt2 = tuple(res['approx'][(j+1)%len(res['approx'])][0])
            cv2.line(vis, pt1, pt2, (0, 0, 255), 1)
        
        ax.imshow(vis)
        ax.set_title(f"epsilon={res['ratio']:.3f}\n{res['vertices']} vertices")
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('轮廓检测教程/douglas_peucker_demo.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'douglas_peucker_demo.png'")


def bounding_rectangles_comparison():
    """
    外接矩形对比
    正矩形 vs 最小外接矩形
    """
    print("\n" + "="*70)
    print("Bounding Rectangles Comparison")
    print("="*70)
    
    print("\n两种外接矩形:")
    print("  1. 正矩形 (boundingRect): 边平行于坐标轴")
    print("  2. 最小矩形 (minAreaRect): 面积最小的矩形")
    
    # 创建旋转的矩形
    img = np.zeros((400, 600), dtype=np.uint8)
    
    shapes = []
    
    # 旋转矩形1 (30度)
    center1 = (150, 150)
    size1 = (120, 60)
    angle1 = 30
    rect1 = ((center1), (size1), angle1)
    box1 = cv2.boxPoints(rect1)
    box1 = np.int0(box1)
    cv2.fillPoly(img, [box1], 255)
    shapes.append(('Rotated 30°', center1))
    
    # 旋转矩形2 (60度)
    center2 = (450, 150)
    size2 = (100, 50)
    angle2 = 60
    rect2 = ((center2), (size2), angle2)
    box2 = cv2.boxPoints(rect2)
    box2 = np.int0(box2)
    cv2.fillPoly(img, [box2], 255)
    shapes.append(('Rotated 60°', center2))
    
    # 不规则形状
    pts = np.array([[100, 300], [50, 380], [150, 390], [200, 350], [180, 300]], np.int32)
    cv2.fillPoly(img, [pts], 255)
    shapes.append(('Irregular', (125, 345)))
    
    # 椭圆
    cv2.ellipse(img, (450, 320), (80, 40), 45, 0, 360, 255, -1)
    shapes.append(('Ellipse 45°', (450, 320)))
    
    print("\n步骤1: 查找轮廓")
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  - 检测到{len(contours)}个轮廓")
    
    print("\n步骤2: 计算两种外接矩形")
    
    results = []
    for i, (contour, (name, center)) in enumerate(zip(contours, shapes)):
        # 正矩形
        x, y, w, h = cv2.boundingRect(contour)
        rect_area = w * h
        
        # 最小外接矩形
        min_rect = cv2.minAreaRect(contour)
        min_box = cv2.boxPoints(min_rect)
        min_box = np.int0(min_box)
        min_area = min_rect[1][0] * min_rect[1][1]
        
        # 轮廓面积
        contour_area = cv2.contourArea(contour)
        
        # 面积利用率
        rect_efficiency = contour_area / rect_area * 100 if rect_area > 0 else 0
        min_efficiency = contour_area / min_area * 100 if min_area > 0 else 0
        
        results.append({
            'name': name,
            'contour': contour,
            'rect': (x, y, w, h),
            'rect_area': rect_area,
            'min_rect': min_rect,
            'min_box': min_box,
            'min_area': min_area,
            'contour_area': contour_area,
            'rect_eff': rect_efficiency,
            'min_eff': min_efficiency
        })
        
        print(f"\n  {name}:")
        print(f"    轮廓面积: {contour_area:.0f}")
        print(f"    正矩形: {rect_area:.0f} (利用率: {rect_efficiency:.1f}%)")
        print(f"    最小矩形: {min_area:.0f} (利用率: {min_efficiency:.1f}%)")
        print(f"    面积节省: {(rect_area - min_area)/rect_area*100:.1f}%")
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    
    # 原始图像
    plt.subplot(3, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image\n4 shapes')
    plt.axis('off')
    
    # 每个形状的对比
    for i, res in enumerate(results):
        # 正矩形
        ax1 = plt.subplot(3, 3, i*2+2)
        vis1 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        x, y, w, h = res['rect']
        cv2.rectangle(vis1, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.drawContours(vis1, [res['contour']], -1, (255, 0, 0), 2)
        plt.imshow(cv2.cvtColor(vis1, cv2.COLOR_BGR2RGB))
        plt.title(f"{res['name']}\nBounding Rect\nEff: {res['rect_eff']:.1f}%")
        plt.axis('off')
        
        # 最小矩形
        ax2 = plt.subplot(3, 3, i*2+3)
        vis2 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(vis2, [res['min_box']], 0, (0, 255, 0), 2)
        cv2.drawContours(vis2, [res['contour']], -1, (255, 0, 0), 2)
        plt.imshow(cv2.cvtColor(vis2, cv2.COLOR_BGR2RGB))
        plt.title(f"{res['name']}\nMin Area Rect\nEff: {res['min_eff']:.1f}%")
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('轮廓检测教程/bounding_rectangles.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'bounding_rectangles.png'")


def circle_ellipse_fitting():
    """
    圆形和椭圆拟合
    最小外接圆 vs 拟合椭圆
    """
    print("\n" + "="*70)
    print("Circle and Ellipse Fitting")
    print("="*70)
    
    print("\n两种拟合方法:")
    print("  1. 最小外接圆 (minEnclosingCircle): 包含所有点的最小圆")
    print("  2. 拟合椭圆 (fitEllipse): 最佳拟合的椭圆")
    
    # 创建不同形状
    img = np.zeros((400, 600), dtype=np.uint8)
    
    # 圆形
    cv2.circle(img, (150, 150), 80, 255, -1)
    
    # 椭圆
    cv2.ellipse(img, (450, 150), (90, 50), 0, 0, 360, 255, -1)
    
    # 不规则圆形
    pts = []
    for angle in range(0, 360, 15):
        r = 70 + np.random.randint(-10, 10)
        x = int(150 + r * np.cos(np.radians(angle)))
        y = int(300 + r * np.sin(np.radians(angle)))
        pts.append([x, y])
    pts = np.array(pts, np.int32)
    cv2.fillPoly(img, [pts], 255)
    
    # 月牙形
    cv2.circle(img, (450, 300), 70, 255, -1)
    cv2.circle(img, (480, 300), 70, 0, -1)
    
    print("\n步骤1: 查找轮廓")
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  - 检测到{len(contours)}个轮廓")
    
    print("\n步骤2: 拟合圆形和椭圆")
    
    shape_names = ['Circle', 'Ellipse', 'Irregular Circle', 'Crescent']
    
    results = []
    for i, (contour, name) in enumerate(zip(contours, shape_names)):
        # 最小外接圆
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        circle_area = np.pi * radius * radius
        
        # 拟合椭圆（需要至少5个点）
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            (ex, ey), (ea, eb), angle = ellipse
            ellipse_area = np.pi * ea/2 * eb/2
        else:
            ellipse = None
            ellipse_area = 0
        
        # 轮廓面积
        contour_area = cv2.contourArea(contour)
        
        # 拟合质量
        circle_fit = contour_area / circle_area * 100 if circle_area > 0 else 0
        ellipse_fit = contour_area / ellipse_area * 100 if ellipse_area > 0 else 0
        
        results.append({
            'name': name,
            'contour': contour,
            'circle': ((int(cx), int(cy)), int(radius)),
            'circle_area': circle_area,
            'circle_fit': circle_fit,
            'ellipse': ellipse,
            'ellipse_area': ellipse_area,
            'ellipse_fit': ellipse_fit,
            'contour_area': contour_area
        })
        
        print(f"\n  {name}:")
        print(f"    轮廓面积: {contour_area:.0f}")
        print(f"    外接圆: 半径={radius:.1f}, 面积={circle_area:.0f}, 拟合度={circle_fit:.1f}%")
        if ellipse:
            print(f"    拟合椭圆: 轴长=({ea:.1f}, {eb:.1f}), 角度={angle:.1f}°")
            print(f"              面积={ellipse_area:.0f}, 拟合度={ellipse_fit:.1f}%")
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    
    # 原始图像
    plt.subplot(3, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image\n4 shapes')
    plt.axis('off')
    
    # 每个形状的拟合结果
    for i, res in enumerate(results):
        # 外接圆
        ax1 = plt.subplot(3, 3, i*2+2)
        vis1 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.circle(vis1, res['circle'][0], res['circle'][1], (0, 255, 0), 2)
        cv2.drawContours(vis1, [res['contour']], -1, (255, 0, 0), 2)
        cv2.circle(vis1, res['circle'][0], 3, (0, 0, 255), -1)
        plt.imshow(cv2.cvtColor(vis1, cv2.COLOR_BGR2RGB))
        plt.title(f"{res['name']}\nMin Enclosing Circle\nFit: {res['circle_fit']:.1f}%")
        plt.axis('off')
        
        # 拟合椭圆
        ax2 = plt.subplot(3, 3, i*2+3)
        vis2 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if res['ellipse']:
            cv2.ellipse(vis2, res['ellipse'], (0, 255, 0), 2)
        cv2.drawContours(vis2, [res['contour']], -1, (255, 0, 0), 2)
        plt.imshow(cv2.cvtColor(vis2, cv2.COLOR_BGR2RGB))
        plt.title(f"{res['name']}\nFitted Ellipse\nFit: {res['ellipse_fit']:.1f}%")
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('轮廓检测教程/circle_ellipse_fitting.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'circle_ellipse_fitting.png'")



def convex_hull_defects():
    """
    凸包与凸性缺陷
    用于手势识别等应用
    """
    print("\n" + "="*70)
    print("Convex Hull and Convexity Defects")
    print("="*70)
    
    print("\n概念:")
    print("  - 凸包: 包含轮廓的最小凸多边形")
    print("  - 凸性缺陷: 轮廓与凸包之间的凹陷区域")
    print("  - 应用: 手势识别、形状分析")
    
    # 创建手形轮廓
    img = np.zeros((500, 700), dtype=np.uint8)
    
    # 手掌
    cv2.ellipse(img, (350, 300), (120, 150), 0, 0, 360, 255, -1)
    
    # 五个手指
    fingers = [
        # 拇指
        [(250, 280), (200, 250), (180, 200), (170, 150)],
        # 食指
        [(300, 150), (290, 100), (285, 50), (280, 20)],
        # 中指
        [(350, 150), (350, 90), (350, 40), (350, 10)],
        # 无名指
        [(400, 150), (410, 100), (415, 60), (420, 30)],
        # 小指
        [(450, 180), (470, 140), (480, 110), (490, 90)]
    ]
    
    for finger in fingers:
        pts = np.array(finger, np.int32)
        for i in range(len(pts)-1):
            cv2.line(img, tuple(pts[i]), tuple(pts[i+1]), 255, 40)
        cv2.circle(img, tuple(pts[-1]), 20, 255, -1)
    
    print("\n步骤1: 查找轮廓")
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = contours[0]
    print(f"  - 轮廓点数: {len(contour)}")
    
    print("\n步骤2: 计算凸包")
    # 凸包
    hull = cv2.convexHull(contour)
    print(f"  - 凸包顶点数: {len(hull)}")
    
    # 凸包索引（用于计算凸性缺陷）
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    
    print("\n步骤3: 计算凸性缺陷")
    # 凸性缺陷
    defects = cv2.convexityDefects(contour, hull_indices)
    
    if defects is not None:
        print(f"  - 检测到{len(defects)}个凸性缺陷")
        
        # 分析缺陷
        significant_defects = []
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            start = tuple(contour[s][0])
            end = tuple(contour[e][0])
            far = tuple(contour[f][0])
            depth = d / 256.0  # 深度（像素）
            
            # 只保留深度足够的缺陷（手指间的凹陷）
            if depth > 20:
                significant_defects.append({
                    'start': start,
                    'end': end,
                    'far': far,
                    'depth': depth
                })
        
        print(f"  - 显著缺陷数: {len(significant_defects)}")
        print(f"  - 估计手指数: {len(significant_defects) + 1}")
    
    # 可视化
    fig = plt.figure(figsize=(18, 6))
    
    # 原始图像
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image\n(Hand Shape)')
    plt.axis('off')
    
    # 凸包
    plt.subplot(1, 3, 2)
    vis1 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(vis1, [contour], -1, (255, 0, 0), 2)
    cv2.drawContours(vis1, [hull], -1, (0, 255, 0), 3)
    plt.imshow(cv2.cvtColor(vis1, cv2.COLOR_BGR2RGB))
    plt.title(f'Convex Hull\nBlue: Contour, Green: Hull')
    plt.axis('off')
    
    # 凸性缺陷
    plt.subplot(1, 3, 3)
    vis2 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(vis2, [contour], -1, (255, 0, 0), 2)
    cv2.drawContours(vis2, [hull], -1, (0, 255, 0), 2)
    
    if defects is not None:
        for defect in significant_defects:
            # 绘制缺陷点
            cv2.circle(vis2, defect['far'], 8, (0, 0, 255), -1)
            # 绘制缺陷线
            cv2.line(vis2, defect['start'], defect['far'], (255, 255, 0), 2)
            cv2.line(vis2, defect['end'], defect['far'], (255, 255, 0), 2)
    
    plt.imshow(cv2.cvtColor(vis2, cv2.COLOR_BGR2RGB))
    plt.title(f'Convexity Defects\nRed: Defect Points\nFingers: {len(significant_defects)+1}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('轮廓检测教程/convex_hull_defects.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'convex_hull_defects.png'")


def practical_application_ocr():
    """
    实际应用: 文字区域检测
    使用外接多边形进行OCR预处理
    """
    print("\n" + "="*70)
    print("Practical Application: Text Region Detection")
    print("="*70)
    
    print("\n应用场景: OCR预处理")
    print("  1. 检测文字区域")
    print("  2. 提取外接矩形")
    print("  3. 透视变换矫正")
    
    # 创建模拟文档图像
    img = np.ones((600, 800), dtype=np.uint8) * 240
    
    # 添加文字区域（用矩形模拟）
    text_regions = [
        # 标题
        (100, 50, 600, 80),
        # 段落1
        (100, 150, 650, 180),
        (100, 190, 680, 220),
        (100, 230, 620, 260),
        # 段落2
        (100, 320, 640, 350),
        (100, 360, 670, 390),
        (100, 400, 600, 430),
        # 图片说明
        (500, 480, 700, 500)
    ]
    
    for x1, y1, x2, y2 in text_regions:
        # 添加噪声使其更真实
        noise = np.random.randint(0, 30, (y2-y1, x2-x1), dtype=np.uint8)
        img[y1:y2, x1:x2] = np.clip(img[y1:y2, x1:x2] - noise - 100, 0, 255)
    
    print("\n步骤1: 二值化")
    _, binary = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
    
    print("\n步骤2: 形态学操作连接文字")
    # 使用矩形核连接同一行的文字
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    
    print("\n步骤3: 查找轮廓")
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  - 检测到{len(contours)}个文字区域")
    
    print("\n步骤4: 提取文字区域")
    text_boxes = []
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < 500:  # 过滤小区域
            continue
        
        # 外接矩形
        x, y, w, h = cv2.boundingRect(contour)
        
        # 最小外接矩形
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        
        # 计算倾斜角度
        angle = rect[2]
        if angle < -45:
            angle = 90 + angle
        
        text_boxes.append({
            'rect': (x, y, w, h),
            'min_rect': rect,
            'box': box,
            'angle': angle,
            'area': area
        })
        
        print(f"  区域{i+1}: 位置=({x},{y}), 大小=({w}x{h}), 角度={angle:.1f}°")
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    
    # 原始图像
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image\n(Simulated Document)')
    plt.axis('off')
    
    # 二值化
    plt.subplot(2, 3, 2)
    plt.imshow(binary, cmap='gray')
    plt.title('Binary Image')
    plt.axis('off')
    
    # 膨胀后
    plt.subplot(2, 3, 3)
    plt.imshow(dilated, cmap='gray')
    plt.title('After Dilation\n(Connect Text)')
    plt.axis('off')
    
    # 外接矩形
    plt.subplot(2, 3, 4)
    vis1 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for box_info in text_boxes:
        x, y, w, h = box_info['rect']
        cv2.rectangle(vis1, (x, y), (x+w, y+h), (0, 255, 0), 2)
    plt.imshow(cv2.cvtColor(vis1, cv2.COLOR_BGR2RGB))
    plt.title(f'Bounding Rectangles\n{len(text_boxes)} regions')
    plt.axis('off')
    
    # 最小外接矩形
    plt.subplot(2, 3, 5)
    vis2 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for box_info in text_boxes:
        cv2.drawContours(vis2, [box_info['box']], 0, (0, 255, 0), 2)
    plt.imshow(cv2.cvtColor(vis2, cv2.COLOR_BGR2RGB))
    plt.title('Min Area Rectangles\n(Rotated)')
    plt.axis('off')
    
    # 提取的文字区域
    plt.subplot(2, 3, 6)
    vis3 = np.ones_like(img) * 255
    y_offset = 10
    for box_info in text_boxes:
        x, y, w, h = box_info['rect']
        if y_offset + h < vis3.shape[0]:
            roi = img[y:y+h, x:x+w]
            vis3[y_offset:y_offset+h, 10:10+w] = roi
            cv2.rectangle(vis3, (10, y_offset), (10+w, y_offset+h), 0, 2)
            y_offset += h + 10
    plt.imshow(vis3, cmap='gray')
    plt.title('Extracted Text Regions')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('轮廓检测教程/text_region_detection.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'text_region_detection.png'")


def practical_application_shape_sorting():
    """
    实际应用: 形状分类与排序
    使用多边形逼近进行形状识别
    """
    print("\n" + "="*70)
    print("Practical Application: Shape Sorting")
    print("="*70)
    
    print("\n应用场景: 工业零件分类")
    print("  1. 检测零件轮廓")
    print("  2. 多边形逼近识别形状")
    print("  3. 按形状分类统计")
    
    # 创建混合零件图像
    img = np.zeros((500, 700), dtype=np.uint8)
    
    shapes_info = []
    
    # 随机生成不同形状
    np.random.seed(42)
    
    for i in range(20):
        x = np.random.randint(50, 650)
        y = np.random.randint(50, 450)
        size = np.random.randint(20, 40)
        shape_type = np.random.choice(['triangle', 'rectangle', 'pentagon', 'circle'])
        
        if shape_type == 'triangle':
            pts = np.array([
                [x, y-size], [x-size, y+size], [x+size, y+size]
            ], np.int32)
            cv2.fillPoly(img, [pts], 255)
            shapes_info.append('triangle')
        
        elif shape_type == 'rectangle':
            cv2.rectangle(img, (x-size, y-size), (x+size, y+size), 255, -1)
            shapes_info.append('rectangle')
        
        elif shape_type == 'pentagon':
            pts = []
            for angle in range(0, 360, 72):
                px = int(x + size * np.cos(np.radians(angle-90)))
                py = int(y + size * np.sin(np.radians(angle-90)))
                pts.append([px, py])
            pts = np.array(pts, np.int32)
            cv2.fillPoly(img, [pts], 255)
            shapes_info.append('pentagon')
        
        else:  # circle
            cv2.circle(img, (x, y), size, 255, -1)
            shapes_info.append('circle')
    
    print(f"\n生成了{len(shapes_info)}个随机形状")
    
    print("\n步骤1: 查找轮廓")
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  - 检测到{len(contours)}个轮廓")
    
    print("\n步骤2: 形状识别")
    
    def classify_shape(contour):
        """根据多边形逼近识别形状"""
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        vertices = len(approx)
        
        # 计算圆形度
        area = cv2.contourArea(contour)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        if vertices == 3:
            return 'Triangle', (255, 0, 0)
        elif vertices == 4:
            return 'Rectangle', (0, 255, 0)
        elif vertices == 5:
            return 'Pentagon', (0, 0, 255)
        elif circularity > 0.8:
            return 'Circle', (255, 255, 0)
        else:
            return 'Unknown', (128, 128, 128)
    
    # 分类统计
    classification = {}
    classified_contours = []
    
    for contour in contours:
        if cv2.contourArea(contour) < 100:  # 过滤小轮廓
            continue
        
        shape_name, color = classify_shape(contour)
        classified_contours.append((contour, shape_name, color))
        
        if shape_name in classification:
            classification[shape_name] += 1
        else:
            classification[shape_name] = 1
    
    print("\n分类结果:")
    for shape, count in sorted(classification.items()):
        print(f"  {shape}: {count}个")
    
    # 可视化
    fig = plt.figure(figsize=(18, 6))
    
    # 原始图像
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title(f'Original Image\n{len(contours)} shapes')
    plt.axis('off')
    
    # 分类结果
    plt.subplot(1, 3, 2)
    vis = np.zeros((*img.shape, 3), dtype=np.uint8)
    for contour, shape_name, color in classified_contours:
        cv2.drawContours(vis, [contour], -1, color, 2)
        # 标注形状名
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            cv2.putText(vis, shape_name[0], (cx-5, cy+5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    plt.imshow(vis)
    plt.title('Classification Result\nRed:Triangle Green:Rectangle\nBlue:Pentagon Yellow:Circle')
    plt.axis('off')
    
    # 统计图表
    plt.subplot(1, 3, 3)
    shapes = list(classification.keys())
    counts = list(classification.values())
    colors_bar = [(255/255, 0, 0), (0, 255/255, 0), (0, 0, 255/255), (255/255, 255/255, 0)]
    plt.bar(shapes, counts, color=colors_bar[:len(shapes)])
    plt.xlabel('Shape Type')
    plt.ylabel('Count')
    plt.title('Shape Distribution')
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('轮廓检测教程/shape_sorting.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'shape_sorting.png'")


def main():
    """
    主函数
    """
    print("\n" + "="*70)
    print("Contour Polygon Fitting Tutorial")
    print("="*70)
    print("\n本教程深入讲解轮廓的多边形拟合和外接图形")
    print("\n包含内容:")
    print("  1. Douglas-Peucker算法原理")
    print("  2. 外接矩形对比（正矩形 vs 最小矩形）")
    print("  3. 圆形和椭圆拟合")
    print("  4. 凸包与凸性缺陷")
    print("  5. 实际应用案例")
    
    while True:
        print("\n" + "="*70)
        print("选择演示:")
        print("="*70)
        print("  1. Douglas-Peucker算法演示")
        print("  2. 外接矩形对比")
        print("  3. 圆形和椭圆拟合")
        print("  4. 凸包与凸性缺陷")
        print("  5. 应用: 文字区域检测")
        print("  6. 应用: 形状分类排序")
        print("  7. 运行所有演示")
        print("  0. 退出")
        
        choice = input("\n请输入选择 (0-7): ").strip()
        
        if choice == '1':
            douglas_peucker_demo()
        elif choice == '2':
            bounding_rectangles_comparison()
        elif choice == '3':
            circle_ellipse_fitting()
        elif choice == '4':
            convex_hull_defects()
        elif choice == '5':
            practical_application_ocr()
        elif choice == '6':
            practical_application_shape_sorting()
        elif choice == '7':
            print("\n运行所有演示...")
            douglas_peucker_demo()
            bounding_rectangles_comparison()
            circle_ellipse_fitting()
            convex_hull_defects()
            practical_application_ocr()
            practical_application_shape_sorting()
            print("\n" + "="*70)
            print("所有演示完成！")
            print("="*70)
        elif choice == '0':
            print("\n退出教程。再见！")
            break
        else:
            print("\n无效选择，请重试。")


if __name__ == "__main__":
    main()
