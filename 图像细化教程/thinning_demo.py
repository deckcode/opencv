"""
图像细化教学Demo
==================

应用场景：
    图像细化用于将二值图像中的形状细化为单像素宽的骨架
    常用于字符识别、指纹识别、道路提取等
    
数据流分析：
    原始图像 → 二值化 → 细化算法 → 骨架提取 → 特征分析

原理说明：
    细化是一种形态学操作，通过迭代删除边界像素，保留形状的拓扑结构
    主要算法：
    - Zhang-Suen算法：经典的并行细化算法
    - Guo-Hall算法：改进的快速细化算法
    - 形态学细化：基于击中击不中变换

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


def zhang_suen_thinning(img):
    """
    Zhang-Suen细化算法实现
    
    算法步骤：
    1. 迭代两个子步骤直到收敛
    2. 子步骤1：删除满足条件的像素
    3. 子步骤2：删除满足另一组条件的像素
    
    删除条件：
    - 2 <= N(P1) <= 6  (8邻域中前景像素数)
    - S(P1) = 1        (0->1的转换次数)
    - P2*P4*P6 = 0     (特定位置的像素)
    - P4*P6*P8 = 0     (特定位置的像素)
    """
    img = img.copy()
    img[img > 0] = 1  # 转换为0和1
    
    # 定义8邻域的偏移
    # P9 P2 P3
    # P8 P1 P4
    # P7 P6 P5
    
    def neighbors(x, y):
        """获取8邻域像素值"""
        return [img[x-1,y], img[x-1,y+1], img[x,y+1], img[x+1,y+1],
                img[x+1,y], img[x+1,y-1], img[x,y-1], img[x-1,y-1]]
    
    def transitions(neighbors):
        """计算0->1的转换次数"""
        n = neighbors + neighbors[0:1]  # 循环
        return sum((n1, n2) == (0, 1) for n1, n2 in zip(n, n[1:]))
    
    changing = True
    iterations = 0
    
    while changing:
        changing = False
        iterations += 1
        
        # 子迭代1
        to_delete = []
        rows, cols = img.shape
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                if img[i,j] == 1:
                    P2,P3,P4,P5,P6,P7,P8,P9 = neighbors(i, j)
                    N = sum([P2,P3,P4,P5,P6,P7,P8,P9])
                    S = transitions([P2,P3,P4,P5,P6,P7,P8,P9])
                    
                    if (2 <= N <= 6 and S == 1 and 
                        P2*P4*P6 == 0 and P4*P6*P8 == 0):
                        to_delete.append((i,j))
        
        for i, j in to_delete:
            img[i,j] = 0
            changing = True
        
        # 子迭代2
        to_delete = []
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                if img[i,j] == 1:
                    P2,P3,P4,P5,P6,P7,P8,P9 = neighbors(i, j)
                    N = sum([P2,P3,P4,P5,P6,P7,P8,P9])
                    S = transitions([P2,P3,P4,P5,P6,P7,P8,P9])
                    
                    if (2 <= N <= 6 and S == 1 and 
                        P2*P4*P8 == 0 and P2*P6*P8 == 0):
                        to_delete.append((i,j))
        
        for i, j in to_delete:
            img[i,j] = 0
            changing = True
    
    img[img > 0] = 255
    return img, iterations


def morphological_thinning(img, iterations=-1):
    """
    OpenCV形态学细化
    使用cv2.ximgproc.thinning (需要opencv-contrib-python)
    """
    try:
        # 尝试使用OpenCV的细化函数
        thinned = cv2.ximgproc.thinning(img, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        return thinned, "Zhang-Suen"
    except:
        # 如果没有contrib模块，使用自定义实现
        return zhang_suen_thinning(img)


def basic_thinning_demo():
    """
    基础细化示例
    演示不同形状的细化效果
    """
    print("\n" + "="*70)
    print("基础图像细化示例")
    print("="*70)
    
    # 创建测试图像 - 矩形
    img1 = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(img1, (50, 50), (150, 150), 255, -1)
    
    # 创建测试图像 - 圆形
    img2 = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(img2, (100, 100), 60, 255, -1)
    
    # 创建测试图像 - 字母
    img3 = np.zeros((200, 200), dtype=np.uint8)
    cv2.putText(img3, 'A', (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 4, 255, 20)
    
    print("\n步骤1: 准备测试图像")
    print("  - 矩形、圆形、字母")
    
    print("\n步骤2: 应用细化算法")
    thin1, iter1 = zhang_suen_thinning(img1)
    thin2, iter2 = zhang_suen_thinning(img2)
    thin3, iter3 = zhang_suen_thinning(img3)
    
    print(f"  - 矩形细化: {iter1}次迭代")
    print(f"  - 圆形细化: {iter2}次迭代")
    print(f"  - 字母细化: {iter3}次迭代")
    
    # 可视化
    fig = plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img1, cmap='gray')
    plt.title('原始图像: 矩形')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(img2, cmap='gray')
    plt.title('原始图像: 圆形')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(img3, cmap='gray')
    plt.title('原始图像: 字母A')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(thin1, cmap='gray')
    plt.title(f'细化结果\n({iter1}次迭代)')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(thin2, cmap='gray')
    plt.title(f'细化结果\n({iter2}次迭代)')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    plt.imshow(thin3, cmap='gray')
    plt.title(f'细化结果\n({iter3}次迭代)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('thinning_basic.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'thinning_basic.png'")


def thinning_process_visualization():
    """
    细化过程可视化
    展示迭代过程中的变化
    """
    print("\n" + "="*70)
    print("细化过程可视化")
    print("="*70)
    
    # 创建测试图像
    img = np.zeros((150, 150), dtype=np.uint8)
    cv2.circle(img, (75, 75), 50, 255, -1)
    
    print("\n记录细化的每一步...")
    
    # 修改zhang_suen算法以记录中间步骤
    img_copy = img.copy()
    img_copy[img_copy > 0] = 1
    
    steps = [img.copy()]  # 保存原始图像
    
    def neighbors(img, x, y):
        return [img[x-1,y], img[x-1,y+1], img[x,y+1], img[x+1,y+1],
                img[x+1,y], img[x+1,y-1], img[x,y-1], img[x-1,y-1]]
    
    def transitions(neighbors):
        n = neighbors + neighbors[0:1]
        return sum((n1, n2) == (0, 1) for n1, n2 in zip(n, n[1:]))
    
    changing = True
    iteration = 0
    
    while changing and iteration < 10:  # 限制显示前10次迭代
        changing = False
        iteration += 1
        
        # 子迭代1
        to_delete = []
        rows, cols = img_copy.shape
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                if img_copy[i,j] == 1:
                    P2,P3,P4,P5,P6,P7,P8,P9 = neighbors(img_copy, i, j)
                    N = sum([P2,P3,P4,P5,P6,P7,P8,P9])
                    S = transitions([P2,P3,P4,P5,P6,P7,P8,P9])
                    
                    if (2 <= N <= 6 and S == 1 and 
                        P2*P4*P6 == 0 and P4*P6*P8 == 0):
                        to_delete.append((i,j))
        
        for i, j in to_delete:
            img_copy[i,j] = 0
            changing = True
        
        # 子迭代2
        to_delete = []
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                if img_copy[i,j] == 1:
                    P2,P3,P4,P5,P6,P7,P8,P9 = neighbors(img_copy, i, j)
                    N = sum([P2,P3,P4,P5,P6,P7,P8,P9])
                    S = transitions([P2,P3,P4,P5,P6,P7,P8,P9])
                    
                    if (2 <= N <= 6 and S == 1 and 
                        P2*P4*P8 == 0 and P2*P6*P8 == 0):
                        to_delete.append((i,j))
        
        for i, j in to_delete:
            img_copy[i,j] = 0
            changing = True
        
        # 保存当前状态
        step_img = img_copy.copy()
        step_img[step_img > 0] = 255
        steps.append(step_img)
    
    print(f"  - 总共{len(steps)-1}次迭代")
    
    # 可视化前9步
    fig = plt.figure(figsize=(15, 10))
    
    for i, step_img in enumerate(steps[:9]):
        plt.subplot(3, 3, i+1)
        plt.imshow(step_img, cmap='gray')
        if i == 0:
            plt.title('原始图像')
        else:
            plt.title(f'迭代 {i}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('thinning_process.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("过程图已保存为 'thinning_process.png'")


def fingerprint_thinning():
    """
    应用1: 指纹细化
    模拟指纹图像的细化处理
    """
    print("\n" + "="*70)
    print("应用1: 指纹细化")
    print("="*70)
    
    # 创建模拟指纹图像
    img = np.zeros((300, 300), dtype=np.uint8)
    
    # 绘制指纹纹路（同心圆弧）
    for r in range(30, 150, 20):
        cv2.ellipse(img, (150, 150), (r, r), 0, 0, 360, 255, 8)
    
    # 添加一些断裂和特征点
    cv2.line(img, (150, 50), (150, 100), 0, 10)
    cv2.circle(img, (200, 150), 5, 0, -1)
    
    print("\n步骤1: 创建模拟指纹图像")
    print(f"  - 图像大小: {img.shape}")
    
    print("\n步骤2: 应用细化算法")
    thinned, iterations = zhang_suen_thinning(img)
    print(f"  - 迭代次数: {iterations}")
    
    print("\n步骤3: 提取特征点")
    # 查找端点和分叉点
    endpoints = []
    bifurcations = []
    
    rows, cols = thinned.shape
    for i in range(1, rows-1):
        for j in range(1, cols-1):
            if thinned[i,j] == 255:
                # 计算8邻域中的前景像素数
                neighbors = [
                    thinned[i-1,j-1], thinned[i-1,j], thinned[i-1,j+1],
                    thinned[i,j-1], thinned[i,j+1],
                    thinned[i+1,j-1], thinned[i+1,j], thinned[i+1,j+1]
                ]
                count = sum(n == 255 for n in neighbors)
                
                if count == 1:
                    endpoints.append((j, i))  # 端点
                elif count >= 3:
                    bifurcations.append((j, i))  # 分叉点
    
    print(f"  - 检测到{len(endpoints)}个端点")
    print(f"  - 检测到{len(bifurcations)}个分叉点")
    
    # 可视化
    fig = plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始指纹图像')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(thinned, cmap='gray')
    plt.title(f'细化结果\n({iterations}次迭代)')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    # 标记特征点
    result = cv2.cvtColor(thinned, cv2.COLOR_GRAY2BGR)
    for x, y in endpoints:
        cv2.circle(result, (x, y), 3, (0, 255, 0), -1)  # 绿色端点
    for x, y in bifurcations:
        cv2.circle(result, (x, y), 3, (0, 0, 255), -1)  # 红色分叉点
    
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f'特征点提取\n绿色:端点({len(endpoints)}) 红色:分叉({len(bifurcations)})')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('fingerprint_thinning.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'fingerprint_thinning.png'")


def text_recognition_thinning():
    """
    应用2: 文字识别预处理
    细化手写文字以提取笔画特征
    """
    print("\n" + "="*70)
    print("应用2: 文字识别预处理")
    print("="*70)
    
    # 创建手写文字图像
    img = np.zeros((200, 600), dtype=np.uint8)
    
    # 使用PIL绘制中文文字
    try:
        pil_img = Image.fromarray(img)
        draw = ImageDraw.Draw(pil_img)
        font = ImageFont.truetype(CHINESE_FONT_PATH, 80)
        draw.text((50, 50), "细化", font=font, fill=255)
        img = np.array(pil_img)
    except:
        # 如果无法加载中文字体，使用英文
        cv2.putText(img, 'THIN', (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 15)
    
    print("\n步骤1: 准备文字图像")
    
    print("\n步骤2: 应用细化")
    thinned, iterations = zhang_suen_thinning(img)
    print(f"  - 迭代次数: {iterations}")
    
    print("\n步骤3: 分析笔画特征")
    # 计算笔画宽度（原始）
    original_pixels = np.sum(img == 255)
    thinned_pixels = np.sum(thinned == 255)
    reduction_ratio = (1 - thinned_pixels / original_pixels) * 100
    
    print(f"  - 原始像素数: {original_pixels}")
    print(f"  - 细化后像素数: {thinned_pixels}")
    print(f"  - 压缩率: {reduction_ratio:.1f}%")
    
    # 可视化
    fig = plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title(f'原始文字\n像素数: {original_pixels}')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(thinned, cmap='gray')
    plt.title(f'细化结果\n像素数: {thinned_pixels}')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    # 叠加显示
    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    overlay[thinned == 255] = [0, 0, 255]  # 红色显示骨架
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title(f'骨架叠加\n压缩率: {reduction_ratio:.1f}%')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('text_thinning.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'text_thinning.png'")


def road_extraction():
    """
    应用3: 道路提取
    从卫星图像中提取道路中心线
    """
    print("\n" + "="*70)
    print("应用3: 道路中心线提取")
    print("="*70)
    
    # 创建模拟道路网络
    img = np.zeros((400, 400), dtype=np.uint8)
    
    # 绘制道路（粗线）
    cv2.line(img, (50, 200), (350, 200), 255, 30)  # 水平道路
    cv2.line(img, (200, 50), (200, 350), 255, 30)  # 垂直道路
    cv2.line(img, (100, 100), (300, 300), 255, 25)  # 对角道路
    
    print("\n步骤1: 创建道路图像")
    print(f"  - 图像大小: {img.shape}")
    
    print("\n步骤2: 提取道路中心线")
    thinned, iterations = zhang_suen_thinning(img)
    print(f"  - 迭代次数: {iterations}")
    
    print("\n步骤3: 分析道路网络")
    # 查找交叉点
    intersections = []
    rows, cols = thinned.shape
    for i in range(1, rows-1):
        for j in range(1, cols-1):
            if thinned[i,j] == 255:
                neighbors = [
                    thinned[i-1,j-1], thinned[i-1,j], thinned[i-1,j+1],
                    thinned[i,j-1], thinned[i,j+1],
                    thinned[i+1,j-1], thinned[i+1,j], thinned[i+1,j+1]
                ]
                count = sum(n == 255 for n in neighbors)
                
                if count >= 3:  # 交叉点
                    intersections.append((j, i))
    
    print(f"  - 检测到{len(intersections)}个交叉点")
    
    # 可视化
    fig = plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始道路图像')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(thinned, cmap='gray')
    plt.title(f'道路中心线\n({iterations}次迭代)')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    # 标记交叉点
    result = cv2.cvtColor(thinned, cv2.COLOR_GRAY2BGR)
    for x, y in intersections:
        cv2.circle(result, (x, y), 5, (0, 0, 255), -1)
    
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f'交叉点标记\n共{len(intersections)}个')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('road_extraction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'road_extraction.png'")


def main():
    """
    主函数：运行所有示例
    """
    print("=" * 70)
    print("图像细化教学Demo")
    print("=" * 70)
    print("\n图像细化是形态学中的重要操作")
    print("主要应用:")
    print("  1. 指纹识别 - 提取指纹特征点")
    print("  2. 文字识别 - 提取笔画骨架")
    print("  3. 道路提取 - 提取道路中心线")
    print("  4. 医学图像 - 血管骨架提取")
    
    # 1. 基础细化
    basic_thinning_demo()
    
    # 2. 细化过程可视化
    thinning_process_visualization()
    
    # 3. 指纹细化
    fingerprint_thinning()
    
    # 4. 文字识别
    text_recognition_thinning()
    
    # 5. 道路提取
    road_extraction()
    
    print("\n" + "=" * 70)
    print("Demo运行完成！所有结果图已保存。")
    print("=" * 70)
    print("\n关键要点:")
    print("  1. 细化将形状细化为单像素宽的骨架")
    print("  2. Zhang-Suen算法是经典的细化算法")
    print("  3. 细化保留形状的拓扑结构")
    print("  4. 广泛应用于模式识别和图像分析")


if __name__ == "__main__":
    main()
