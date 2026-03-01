"""
图像分割教学Demo
==================

包含三大核心技术：
1. 积分图像 (Integral Image)
2. 漫水填充 (Flood Fill)
3. 分水岭算法 (Watershed)

应用场景：
- 目标分割
- 区域填充
- 物体分离
- 图像分析

核心函数：
- cv2.integral() - 计算积分图像
- cv2.floodFill() - 漫水填充
- cv2.watershed() - 分水岭分割

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time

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


def integral_image_demo():
    """
    积分图像演示
    快速计算矩形区域的像素和
    """
    print("\n" + "="*70)
    print("Integral Image Demo")
    print("="*70)
    
    print("\n什么是积分图像？")
    print("  积分图像是一种预处理技术，用于快速计算矩形区域的像素和")
    print("  I(x,y) = Σ(i≤x, j≤y) img(i,j)")
    
    print("\n优势：")
    print("  - O(1)时间复杂度计算任意矩形区域和")
    print("  - 适用于滑动窗口、特征提取等")
    
    # 创建测试图像
    img = np.zeros((200, 200), dtype=np.uint8)
    
    # 添加不同亮度的矩形
    cv2.rectangle(img, (20, 20), (80, 80), 100, -1)
    cv2.rectangle(img, (100, 20), (180, 80), 200, -1)
    cv2.rectangle(img, (20, 100), (80, 180), 150, -1)
    cv2.rectangle(img, (100, 100), (180, 180), 250, -1)
    
    print("\n步骤1: 计算积分图像")
    # 计算积分图像
    integral = cv2.integral(img)
    
    print(f"  - 原始图像大小: {img.shape}")
    print(f"  - 积分图像大小: {integral.shape}")  # 注意：大小会+1
    print(f"  - 积分图像数据类型: {integral.dtype}")
    
    print("\n步骤2: 使用积分图像快速计算区域和")
    
    # 定义几个测试区域
    regions = [
        ("左上", (20, 20, 80, 80)),
        ("右上", (100, 20, 180, 80)),
        ("左下", (20, 100, 80, 180)),
        ("右下", (100, 100, 180, 180))
    ]
    
    def calc_region_sum_naive(img, x1, y1, x2, y2):
        """朴素方法：直接求和"""
        return np.sum(img[y1:y2, x1:x2])
    
    def calc_region_sum_integral(integral, x1, y1, x2, y2):
        """积分图像方法：O(1)时间"""
        # 积分图像公式：
        # sum = I(x2,y2) - I(x1,y2) - I(x2,y1) + I(x1,y1)
        return (integral[y2, x2] - integral[y1, x2] - 
                integral[y2, x1] + integral[y1, x1])
    
    print("\n性能对比：")
    for name, (x1, y1, x2, y2) in regions:
        # 朴素方法
        start = time.time()
        sum_naive = calc_region_sum_naive(img, x1, y1, x2, y2)
        time_naive = (time.time() - start) * 1000000  # 微秒
        
        # 积分图像方法
        start = time.time()
        sum_integral = calc_region_sum_integral(integral, x1, y1, x2, y2)
        time_integral = (time.time() - start) * 1000000
        
        print(f"  {name}区域:")
        print(f"    朴素方法: {sum_naive:.0f} ({time_naive:.2f}μs)")
        print(f"    积分图像: {sum_integral:.0f} ({time_integral:.2f}μs)")
        print(f"    加速比: {time_naive/time_integral:.1f}x")
    
    # 可视化
    fig = plt.figure(figsize=(18, 6))
    
    # 原始图像
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    for name, (x1, y1, x2, y2) in regions:
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                            fill=False, edgecolor='red', linewidth=2)
        plt.gca().add_patch(rect)
        plt.text(x1+5, y1+15, name, color='red', fontsize=10)
    plt.title('Original Image\n(Test Regions)')
    plt.axis('off')
    
    # 积分图像
    plt.subplot(1, 3, 2)
    plt.imshow(integral, cmap='viridis')
    plt.colorbar(label='Cumulative Sum')
    plt.title('Integral Image\n(Cumulative Sum)')
    plt.axis('off')
    
    # 3D可视化
    ax = fig.add_subplot(1, 3, 3, projection='3d')
    x = np.arange(0, integral.shape[1], 5)
    y = np.arange(0, integral.shape[0], 5)
    X, Y = np.meshgrid(x, y)
    Z = integral[Y, X]
    ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Integral Value')
    ax.set_title('Integral Image (3D View)')
    
    plt.tight_layout()
    plt.savefig('integral_image.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'integral_image.png'")


def flood_fill_demo():
    """
    漫水填充演示
    从种子点开始填充连通区域
    """
    print("\n" + "="*70)
    print("Flood Fill Demo")
    print("="*70)
    
    print("\n什么是漫水填充？")
    print("  从种子点开始，填充所有连通的相似像素")
    print("  类似于画图软件的\"油漆桶\"工具")
    
    print("\n应用场景：")
    print("  - 区域选择和填充")
    print("  - 图像修复")
    print("  - 连通域标记")
    print("  - 交互式分割")
    
    # 创建测试图像
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # 绘制不同形状
    cv2.circle(img, (150, 150), 80, (200, 200, 200), -1)
    cv2.rectangle(img, (300, 50), (500, 250), (180, 180, 180), -1)
    cv2.ellipse(img, (200, 320), (100, 60), 0, 0, 360, (220, 220, 220), -1)
    cv2.circle(img, (450, 320), 70, (190, 190, 190), -1)
    
    # 添加边界
    cv2.rectangle(img, (10, 10), (590, 390), (100, 100, 100), 3)
    
    print("\n步骤1: 准备测试图像")
    print(f"  - 图像大小: {img.shape}")
    print(f"  - 包含4个不同灰度的形状")
    
    print("\n步骤2: 漫水填充演示")
    
    # 定义填充点和颜色
    fill_points = [
        ("圆形", (150, 150), (255, 0, 0)),      # 红色
        ("矩形", (400, 150), (0, 255, 0)),      # 绿色
        ("椭圆", (200, 320), (0, 0, 255)),      # 蓝色
        ("圆形2", (450, 320), (255, 255, 0))    # 黄色
    ]
    
    results = []
    
    for name, seed_point, new_color in fill_points:
        # 复制图像
        img_copy = img.copy()
        
        # 漫水填充
        # 参数说明：
        # - image: 输入图像
        # - mask: 掩码（可选）
        # - seedPoint: 种子点
        # - newVal: 新颜色
        # - loDiff: 向下的颜色差异
        # - upDiff: 向上的颜色差异
        # - flags: 标志位
        
        # 创建掩码（比原图大2像素）
        h, w = img.shape[:2]
        mask = np.zeros((h+2, w+2), dtype=np.uint8)
        
        # 执行漫水填充
        flags = 4  # 4连通
        flags |= cv2.FLOODFILL_FIXED_RANGE  # 固定范围
        flags |= (255 << 8)  # 掩码值
        
        lo_diff = (10, 10, 10)  # 向下差异
        up_diff = (10, 10, 10)  # 向上差异
        
        area, img_filled, mask_filled, rect = cv2.floodFill(
            img_copy, mask, seed_point, new_color, 
            lo_diff, up_diff, flags
        )
        
        results.append({
            'name': name,
            'seed': seed_point,
            'color': new_color,
            'filled': img_filled,
            'mask': mask_filled,
            'area': area,
            'rect': rect
        })
        
        print(f"\n  {name}:")
        print(f"    种子点: {seed_point}")
        print(f"    填充颜色: {new_color}")
        print(f"    填充像素数: {area}")
        print(f"    边界矩形: {rect}")
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    
    # 原始图像
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    for name, seed, color in fill_points:
        plt.plot(seed[0], seed[1], 'r*', markersize=15)
        plt.text(seed[0]+10, seed[1], name, color='red', fontsize=10)
    plt.title('Original Image\n(Seed Points Marked)')
    plt.axis('off')
    
    # 每个填充结果
    for i, res in enumerate(results, 2):
        # 填充结果
        ax1 = plt.subplot(3, 3, i)
        plt.imshow(cv2.cvtColor(res['filled'], cv2.COLOR_BGR2RGB))
        plt.plot(res['seed'][0], res['seed'][1], 'w*', markersize=15)
        plt.title(f"{res['name']}\nArea: {res['area']} pixels")
        plt.axis('off')
        
        # 掩码
        if i <= 5:
            ax2 = plt.subplot(3, 3, i+4)
            plt.imshow(res['mask'][1:-1, 1:-1], cmap='gray')
            plt.title(f"{res['name']} Mask")
            plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('flood_fill.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'flood_fill.png'")


def flood_fill_interactive():
    """
    交互式漫水填充
    模拟画图软件的油漆桶工具
    """
    print("\n" + "="*70)
    print("Interactive Flood Fill Demo")
    print("="*70)
    
    print("\n交互式填充演示")
    print("  模拟画图软件的油漆桶工具")
    
    # 创建测试图像 - 白色背景
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # 绘制封闭的形状区域，填充不同的灰度值
    # 圆形区域 - 浅灰色
    cv2.circle(img, (150, 200), 80, (220, 220, 220), -1)
    cv2.circle(img, (150, 200), 80, (0, 0, 0), 3)  # 黑色边界
    
    # 矩形区域 - 中灰色
    cv2.rectangle(img, (320, 120), (480, 280), (200, 200, 200), -1)
    cv2.rectangle(img, (320, 120), (480, 280), (0, 0, 0), 3)  # 黑色边界
    
    # 三角形区域1 - 浅灰色
    triangle1 = np.array([[250, 50], [350, 50], [300, 120]], np.int32)
    cv2.fillPoly(img, [triangle1], (210, 210, 210))
    cv2.polylines(img, [triangle1], True, (0, 0, 0), 3)
    
    # 三角形区域2 - 深灰色
    triangle2 = np.array([[250, 320], [350, 320], [300, 380]], np.int32)
    cv2.fillPoly(img, [triangle2], (180, 180, 180))
    cv2.polylines(img, [triangle2], True, (0, 0, 0), 3)
    
    # 添加文字
    cv2.putText(img, 'Click to Fill Regions', (180, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    
    print("\n创建了带封闭区域的测试图像")
    print("  - 圆形区域（浅灰色）")
    print("  - 矩形区域（中灰色）")
    print("  - 上三角区域（浅灰色）")
    print("  - 下三角区域（深灰色）")
    
    # 模拟点击填充 - 选择每个封闭区域的中心点
    click_points = [
        ((150, 200), (255, 100, 100)),  # 圆形中心 - 红色
        ((400, 200), (100, 255, 100)),  # 矩形中心 - 绿色
        ((300, 85), (100, 100, 255)),   # 上三角中心 - 蓝色
        ((300, 350), (255, 255, 100)),  # 下三角中心 - 黄色
    ]
    
    img_result = img.copy()
    
    print("\n模拟点击填充:")
    for i, (point, color) in enumerate(click_points, 1):
        h, w = img_result.shape[:2]
        mask = np.zeros((h+2, w+2), dtype=np.uint8)
        
        # 使用很小的容差，精确填充特定区域
        flags = 4 | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
        area, _, _, rect = cv2.floodFill(
            img_result, mask, point, color, 
            (5, 5, 5), (5, 5, 5), flags
        )
        print(f"  点击{i}: 位置{point}, 颜色{color}, 填充面积={area}像素")
    
    # 可视化
    fig = plt.figure(figsize=(16, 6))
    
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    for i, (point, _) in enumerate(click_points, 1):
        plt.plot(point[0], point[1], 'r*', markersize=20)
        plt.text(point[0]+15, point[1], f'Click {i}', 
                color='red', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    plt.title('Before Fill\n(Click Points Marked)', fontsize=14)
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
    plt.title('After Fill\n(Paint Bucket Effect)', fontsize=14)
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('flood_fill_interactive.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'flood_fill_interactive.png'")
    print("\n说明:")
    print("  - 点击1: 填充圆形区域（红色）")
    print("  - 点击2: 填充矩形区域（绿色）")
    print("  - 点击3: 填充上三角区域（蓝色）")
    print("  - 点击4: 填充下三角区域（黄色）")
    print("  - 每个区域都有明确的边界，填充效果清晰可见")



def watershed_basic_demo():
    """
    分水岭算法基础演示
    用于分离粘连物体
    """
    print("\n" + "="*70)
    print("Watershed Algorithm Basic Demo")
    print("="*70)
    
    print("\n什么是分水岭算法？")
    print("  将图像看作地形图，灰度值代表高度")
    print("  从标记点开始\"注水\"，不同水域相遇处形成分水岭")
    
    print("\n核心思想：")
    print("  1. 将图像转换为梯度图（地形图）")
    print("  2. 标记前景和背景区域（种子点）")
    print("  3. 从种子点开始扩展，形成分水岭")
    
    print("\n应用场景：")
    print("  - 分离粘连物体")
    print("  - 细胞计数")
    print("  - 硬币分离")
    
    # 创建测试图像：三个粘连的圆
    img = np.zeros((400, 600), dtype=np.uint8)
    cv2.circle(img, (150, 200), 80, 255, -1)
    cv2.circle(img, (300, 200), 80, 255, -1)
    cv2.circle(img, (450, 200), 80, 255, -1)
    
    # 添加一些噪声
    noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    print("\n步骤1: 准备测试图像")
    print(f"  - 图像大小: {img.shape}")
    print(f"  - 包含3个粘连的圆形")
    
    print("\n步骤2: 图像预处理")
    # 二值化
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    
    # 形态学操作去噪
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    
    print("  - 二值化")
    print("  - 形态学开运算去噪")
    
    print("\n步骤3: 确定背景区域")
    # 膨胀得到确定的背景
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    
    print("\n步骤4: 确定前景区域")
    # 距离变换
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    
    # 阈值化得到确定的前景
    _, sure_fg = cv2.threshold(dist_transform, 0.5*dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    print("  - 使用距离变换")
    print("  - 阈值化得到前景")
    
    print("\n步骤5: 找到未知区域")
    # 未知区域 = 背景 - 前景
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    print("\n步骤6: 标记连通域")
    # 连通域标记
    _, markers = cv2.connectedComponents(sure_fg)
    
    # 背景标记为1（0是未知区域）
    markers = markers + 1
    
    # 未知区域标记为0
    markers[unknown == 255] = 0
    
    print(f"  - 检测到 {markers.max()} 个区域")
    
    print("\n步骤7: 应用分水岭算法")
    # 转换为彩色图像（分水岭需要3通道）
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # 应用分水岭
    markers = cv2.watershed(img_color, markers)
    
    # 边界标记为-1
    img_color[markers == -1] = [0, 0, 255]  # 红色边界
    
    print("  - 分水岭边界已标记")
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    
    # 原始图像
    plt.subplot(3, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('1. Original Image\n(Touching Objects)')
    plt.axis('off')
    
    # 二值化
    plt.subplot(3, 3, 2)
    plt.imshow(binary, cmap='gray')
    plt.title('2. Binary Image\n(Threshold)')
    plt.axis('off')
    
    # 开运算
    plt.subplot(3, 3, 3)
    plt.imshow(opening, cmap='gray')
    plt.title('3. Opening\n(Noise Removal)')
    plt.axis('off')
    
    # 确定背景
    plt.subplot(3, 3, 4)
    plt.imshow(sure_bg, cmap='gray')
    plt.title('4. Sure Background\n(Dilated)')
    plt.axis('off')
    
    # 距离变换
    plt.subplot(3, 3, 5)
    plt.imshow(dist_transform, cmap='jet')
    plt.colorbar()
    plt.title('5. Distance Transform\n(Topographic Map)')
    plt.axis('off')
    
    # 确定前景
    plt.subplot(3, 3, 6)
    plt.imshow(sure_fg, cmap='gray')
    plt.title('6. Sure Foreground\n(Seeds)')
    plt.axis('off')
    
    # 未知区域
    plt.subplot(3, 3, 7)
    plt.imshow(unknown, cmap='gray')
    plt.title('7. Unknown Region\n(To be Segmented)')
    plt.axis('off')
    
    # 标记
    plt.subplot(3, 3, 8)
    plt.imshow(markers, cmap='nipy_spectral')
    plt.colorbar()
    plt.title('8. Markers\n(Labeled Regions)')
    plt.axis('off')
    
    # 最终结果
    plt.subplot(3, 3, 9)
    plt.imshow(cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB))
    plt.title('9. Watershed Result\n(Red = Boundaries)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('watershed_basic.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'watershed_basic.png'")


def watershed_coins_demo():
    """
    分水岭算法应用：硬币分离
    """
    print("\n" + "="*70)
    print("Watershed Application: Coin Separation")
    print("="*70)
    
    print("\n应用场景：硬币计数和分离")
    
    # 创建硬币图像
    img = np.zeros((500, 700), dtype=np.uint8)
    
    # 绘制多个硬币（紧密贴合，部分重叠）
    coins = [
        # 第一行：紧密排列的硬币
        (100, 150, 55),
        (190, 150, 55),  # 距离缩小，形成粘连
        (280, 150, 55),
        (370, 150, 55),
        (460, 150, 55),
        (550, 150, 55),
        
        # 第二行：更紧密的排列
        (145, 240, 55),  # 与上下行形成三角形粘连
        (235, 240, 55),
        (325, 240, 55),
        (415, 240, 55),
        (505, 240, 55),
        
        # 第三行：高度重叠
        (100, 330, 55),
        (185, 330, 55),  # 重叠更多
        (270, 330, 55),
        (355, 330, 55),
        (440, 330, 55),
        (525, 330, 55),
    ]
    
    for x, y, r in coins:
        cv2.circle(img, (x, y), r, 255, -1)
    
    # 添加噪声
    noise = np.random.randint(0, 20, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    print(f"\n创建了包含 {len(coins)} 个紧密贴合的硬币")
    print("  - 硬币之间距离很小，形成粘连")
    print("  - 模拟实际硬币计数中的挑战场景")
    
    # 预处理
    _, binary = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # 确定背景
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    
    # 距离变换
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    
    # 确定前景（使用更高的阈值以分离紧密贴合的硬币）
    _, sure_fg = cv2.threshold(dist_transform, 0.7*dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # 未知区域
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    # 标记
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    print(f"检测到 {markers.max()-1} 个前景区域")
    
    # 应用分水岭
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(img_color, markers)
    
    # 创建分割结果
    img_result = img_color.copy()
    img_result[markers == -1] = [0, 0, 255]
    
    # 为每个硬币着色
    img_colored = np.zeros_like(img_color)
    colors = np.random.randint(50, 255, (markers.max()+1, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # 背景为黑色
    
    for i in range(markers.shape[0]):
        for j in range(markers.shape[1]):
            if markers[i, j] > 0:
                img_colored[i, j] = colors[markers[i, j]]
    
    # 统计每个硬币的信息
    print("\n硬币统计:")
    for i in range(2, markers.max()+1):
        area = np.sum(markers == i)
        if area > 100:  # 过滤小区域
            y_coords, x_coords = np.where(markers == i)
            center_x = int(np.mean(x_coords))
            center_y = int(np.mean(y_coords))
            print(f"  硬币 {i-1}: 面积={area} 像素, 中心=({center_x}, {center_y})")
    
    # 可视化
    fig = plt.figure(figsize=(18, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image\n(Tightly Packed Coins)')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(dist_transform, cmap='jet')
    plt.colorbar()
    plt.title('Distance Transform\n(Peak = Coin Centers)')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(sure_fg, cmap='gray')
    plt.title('Sure Foreground\n(Coin Seeds)')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(markers, cmap='nipy_spectral')
    plt.colorbar()
    plt.title('Markers\n(Labeled Regions)')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
    plt.title('Watershed Boundaries\n(Red Lines)')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    plt.imshow(cv2.cvtColor(img_colored, cv2.COLOR_BGR2RGB))
    plt.title('Segmented Coins\n(Each Coin = Different Color)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('watershed_coins.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'watershed_coins.png'")


def watershed_cells_demo():
    """
    分水岭算法应用：细胞分离
    """
    print("\n" + "="*70)
    print("Watershed Application: Cell Separation")
    print("="*70)
    
    print("\n应用场景：生物医学图像中的细胞分离")
    
    # 创建细胞图像
    img = np.zeros((400, 600), dtype=np.uint8)
    
    # 绘制多个细胞（椭圆形，紧密贴合和重叠）
    cells = [
        # 第一行：紧密排列
        ((120, 100), (45, 35), 30),
        ((190, 110), (40, 30), 60),   # 紧密贴合
        ((260, 100), (50, 40), 0),
        ((330, 105), (45, 35), -30),
        ((400, 100), (48, 38), 45),
        
        # 第二行：高度重叠
        ((150, 180), (42, 32), -15),  # 与上行重叠
        ((220, 185), (47, 37), 20),
        ((290, 180), (50, 40), 0),
        ((360, 175), (45, 35), 30),
        ((430, 180), (43, 33), -45),
        
        # 第三行：形成细胞团
        ((100, 260), (40, 30), 0),
        ((165, 265), (45, 35), 45),   # 重叠更多
        ((230, 260), (48, 38), -30),
        ((295, 265), (42, 32), 60),
        ((360, 260), (46, 36), 0),
        ((425, 265), (44, 34), -60),
        
        # 第四行：底部细胞群
        ((130, 340), (43, 33), 30),
        ((195, 345), (47, 37), -15),
        ((260, 340), (45, 35), 45),
        ((325, 345), (48, 38), 0),
        ((390, 340), (42, 32), -45),
    ]
    
    for center, axes, angle in cells:
        cv2.ellipse(img, center, axes, angle, 0, 360, 255, -1)
    
    # 添加噪声模拟显微镜图像
    noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    # 高斯模糊模拟光学效果
    img = cv2.GaussianBlur(img, (5, 5), 0)
    
    print(f"\n创建了包含 {len(cells)} 个紧密贴合的细胞")
    print("  - 细胞高度重叠，形成细胞团")
    print("  - 模拟显微镜下的真实细胞分布")
    print("  - 挑战分水岭算法的分离能力")
    
    # 预处理
    _, binary = cv2.threshold(img, 80, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # 确定背景
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    
    # 距离变换
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    
    # 确定前景（使用更高的阈值以分离紧密贴合的细胞）
    _, sure_fg = cv2.threshold(dist_transform, 0.6*dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # 未知区域
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    # 标记
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    print(f"检测到 {markers.max()-1} 个细胞")
    
    # 应用分水岭
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    markers_ws = cv2.watershed(img_color, markers.copy())
    
    # 创建结果图像
    img_result = img_color.copy()
    img_result[markers_ws == -1] = [0, 255, 0]  # 绿色边界
    
    # 为每个细胞着色并标号
    img_labeled = img_color.copy()
    colors = plt.cm.tab20(np.linspace(0, 1, markers.max()+1))[:, :3] * 255
    colors = colors.astype(np.uint8)
    
    cell_info = []
    for i in range(2, markers.max()+1):
        mask = (markers_ws == i).astype(np.uint8)
        area = np.sum(mask)
        
        if area > 100:  # 过滤小区域
            # 着色
            img_labeled[mask == 1] = colors[i]
            
            # 计算中心
            y_coords, x_coords = np.where(mask == 1)
            center_x = int(np.mean(x_coords))
            center_y = int(np.mean(y_coords))
            
            # 标号
            cv2.putText(img_labeled, str(i-1), (center_x-10, center_y+5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 计算周长
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                perimeter = cv2.arcLength(contours[0], True)
                # 圆形度 = 4π*面积/周长²
                circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
                
                cell_info.append({
                    'id': i-1,
                    'area': area,
                    'perimeter': perimeter,
                    'circularity': circularity,
                    'center': (center_x, center_y)
                })
    
    # 打印细胞信息
    print("\n细胞分析结果:")
    print(f"{'ID':<4} {'面积':<8} {'周长':<8} {'圆形度':<8} {'中心'}")
    print("-" * 50)
    for cell in cell_info:
        print(f"{cell['id']:<4} {cell['area']:<8} {cell['perimeter']:<8.1f} "
              f"{cell['circularity']:<8.3f} {cell['center']}")
    
    # 可视化
    fig = plt.figure(figsize=(18, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Image\n(Tightly Packed Cells)')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(binary, cmap='gray')
    plt.title('Binary Image\n(Thresholded)')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(dist_transform, cmap='jet')
    plt.colorbar()
    plt.title('Distance Transform\n(Cell Centers)')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(sure_fg, cmap='gray')
    plt.title('Sure Foreground\n(Cell Seeds)')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
    plt.title('Watershed Boundaries\n(Green Lines)')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    plt.imshow(cv2.cvtColor(img_labeled, cv2.COLOR_BGR2RGB))
    plt.title(f'Segmented Cells\n(Total: {len(cell_info)} cells)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('watershed_cells.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果已保存为 'watershed_cells.png'")


def main():
    """
    主函数：运行所有演示
    """
    print("\n" + "="*70)
    print("图像分割教学Demo")
    print("Image Segmentation Tutorial")
    print("="*70)
    
    print("\n本教程包含以下内容：")
    print("1. 积分图像 (Integral Image)")
    print("   - 快速计算矩形区域和")
    print("   - O(1)时间复杂度")
    print("   - 应用于特征提取")
    
    print("\n2. 漫水填充 (Flood Fill)")
    print("   - 区域填充算法")
    print("   - 类似画图软件的油漆桶")
    print("   - 交互式分割")
    
    print("\n3. 分水岭算法 (Watershed)")
    print("   - 分离粘连物体")
    print("   - 基于标记的分割")
    print("   - 应用于细胞计数、硬币分离")
    
    demos = [
        ("1. Integral Image Demo", integral_image_demo),
        ("2. Flood Fill Demo", flood_fill_demo),
        ("3. Interactive Flood Fill", flood_fill_interactive),
        ("4. Watershed Basic Demo", watershed_basic_demo),
        ("5. Watershed Coins Demo", watershed_coins_demo),
        ("6. Watershed Cells Demo", watershed_cells_demo),
    ]
    
    print("\n" + "="*70)
    print("选择演示:")
    for i, (name, _) in enumerate(demos):
        print(f"  {name}")
    print("  0. Run All Demos")
    print("="*70)
    
    try:
        choice = input("\n请输入选择 (0-6, 默认0): ").strip()
        if not choice:
            choice = "0"
        
        choice = int(choice)
        
        if choice == 0:
            print("\n运行所有演示...\n")
            for name, func in demos:
                print(f"\n{'='*70}")
                print(f"Running: {name}")
                print('='*70)
                func()
                print("\n按Enter继续...")
                input()
        elif 1 <= choice <= len(demos):
            demos[choice-1][1]()
        else:
            print("无效选择！")
    
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("教程结束！")
    print("="*70)


if __name__ == "__main__":
    main()
