"""
距离变换教学Demo
==================

应用场景：
    距离变换用于计算二值图像中每个前景像素到最近背景像素的距离
    
数据流分析：
    原始图像 → 二值化 → 距离变换 → 结果可视化/应用

原理说明：
    距离变换为每个前景像素分配一个值，该值表示该像素到最近背景像素的距离
    常用距离度量：
    - 欧氏距离 (L2): sqrt((x1-x2)² + (y1-y2)²)
    - 曼哈顿距离 (L1): |x1-x2| + |y1-y2|
    - 棋盘距离 (Linf): max(|x1-x2|, |y1-y2|)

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


def basic_distance_transform():
    """
    基础距离变换示例
    演示不同距离度量方法的效果
    """
    print("\n" + "="*70)
    print("基础距离变换示例")
    print("="*70)
    
    # 创建简单的二值图像
    img = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(img, (100, 100), 60, 255, -1)
    
    print("\n步骤1: 创建二值图像")
    print(f"  - 图像大小: {img.shape}")
    print(f"  - 前景像素数: {np.sum(img == 255)}")
    
    # 不同距离类型的距离变换
    # cv2.DIST_L2: 欧氏距离 (最常用)
    # cv2.DIST_L1: 曼哈顿距离
    # cv2.DIST_C: 棋盘距离
    
    print("\n步骤2: 应用不同距离度量")
    
    # 欧氏距离 (L2)
    dist_l2 = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    print(f"  - 欧氏距离: 最大值={dist_l2.max():.2f}")
    
    # 曼哈顿距离 (L1)
    dist_l1 = cv2.distanceTransform(img, cv2.DIST_L1, 5)
    print(f"  - 曼哈顿距离: 最大值={dist_l1.max():.2f}")
    
    # 棋盘距离 (Linf)
    dist_c = cv2.distanceTransform(img, cv2.DIST_C, 5)
    print(f"  - 棋盘距离: 最大值={dist_c.max():.2f}")
    
    # 可视化
    fig = plt.figure(figsize=(16, 4))
    
    plt.subplot(1, 4, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始二值图像')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.imshow(dist_l2, cmap='jet')
    plt.title(f'欧氏距离 (L2)\n最大值: {dist_l2.max():.1f}')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.imshow(dist_l1, cmap='jet')
    plt.title(f'曼哈顿距离 (L1)\n最大值: {dist_l1.max():.1f}')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(1, 4, 4)
    plt.imshow(dist_c, cmap='jet')
    plt.title(f'棋盘距离 (C)\n最大值: {dist_c.max():.1f}')
    plt.colorbar()
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('distance_transform_basic.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'distance_transform_basic.png'")


def distance_metrics_comparison():
    """
    详细对比不同距离度量方法
    """
    print("\n" + "="*70)
    print("距离度量方法对比")
    print("="*70)
    
    # 创建测试图像 - 正方形
    img = np.zeros((150, 150), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (110, 110), 255, -1)
    
    # 计算不同距离
    dist_l2 = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    dist_l1 = cv2.distanceTransform(img, cv2.DIST_L1, 5)
    dist_c = cv2.distanceTransform(img, cv2.DIST_C, 5)
    
    # 提取中心线的距离值进行对比
    center_y = 75
    line_l2 = dist_l2[center_y, :]
    line_l1 = dist_l1[center_y, :]
    line_c = dist_c[center_y, :]
    
    print("\n距离度量特点:")
    print("  1. 欧氏距离 (L2):")
    print("     - 公式: sqrt((x1-x2)² + (y1-y2)²)")
    print("     - 特点: 最符合人类直觉的距离")
    print("     - 应用: 最常用，适合大多数场景")
    
    print("\n  2. 曼哈顿距离 (L1):")
    print("     - 公式: |x1-x2| + |y1-y2|")
    print("     - 特点: 只能沿水平和垂直方向移动")
    print("     - 应用: 城市街区距离，网格路径规划")
    
    print("\n  3. 棋盘距离 (C):")
    print("     - 公式: max(|x1-x2|, |y1-y2|)")
    print("     - 特点: 可以对角移动")
    print("     - 应用: 国际象棋中王的移动距离")
    
    # 可视化
    fig = plt.figure(figsize=(16, 10))
    
    # 显示距离图
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像\n(正方形)')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(dist_l2, cmap='jet')
    plt.title('欧氏距离 (L2)')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(dist_l1, cmap='jet')
    plt.title('曼哈顿距离 (L1)')
    plt.colorbar()
    plt.axis('off')
    
    # 显示等高线
    plt.subplot(2, 3, 4)
    plt.contour(dist_l2, levels=10, cmap='jet')
    plt.title('L2等高线\n(圆形)')
    plt.axis('equal')
    
    plt.subplot(2, 3, 5)
    plt.contour(dist_l1, levels=10, cmap='jet')
    plt.title('L1等高线\n(菱形)')
    plt.axis('equal')
    
    plt.subplot(2, 3, 6)
    plt.contour(dist_c, levels=10, cmap='jet')
    plt.title('C等高线\n(正方形)')
    plt.axis('equal')
    
    plt.tight_layout()
    plt.savefig('distance_metrics_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n对比图已保存为 'distance_metrics_comparison.png'")


def skeleton_extraction():
    """
    应用1: 骨架提取
    使用距离变换提取形状的骨架
    """
    print("\n" + "="*70)
    print("应用1: 骨架提取")
    print("="*70)
    
    # 创建测试图像 - 手形
    img = np.zeros((300, 300), dtype=np.uint8)
    
    # 绘制手掌
    cv2.rectangle(img, (100, 150), (200, 250), 255, -1)
    
    # 绘制手指
    cv2.rectangle(img, (110, 100), (130, 150), 255, -1)  # 食指
    cv2.rectangle(img, (140, 80), (160, 150), 255, -1)   # 中指
    cv2.rectangle(img, (170, 100), (190, 150), 255, -1)  # 无名指
    
    print("\n步骤1: 计算距离变换")
    # 距离变换
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    print(f"  - 最大距离值: {dist.max():.2f}")
    
    print("\n步骤2: 提取骨架")
    # 方法1: 阈值化距离图
    # 骨架通常位于距离值较大的区域
    _, skeleton1 = cv2.threshold(dist, dist.max() * 0.5, 255, cv2.THRESH_BINARY)
    skeleton1 = skeleton1.astype(np.uint8)
    
    # 方法2: 使用形态学骨架化
    skeleton2 = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    temp = img.copy()
    
    while True:
        eroded = cv2.erode(temp, element)
        opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, element)
        subset = eroded - opened
        skeleton2 = cv2.bitwise_or(skeleton2, subset)
        temp = eroded.copy()
        
        if cv2.countNonZero(temp) == 0:
            break
    
    print("\n骨架提取方法:")
    print("  1. 基于距离变换:")
    print("     - 保留距离值大于阈值的像素")
    print("     - 简单快速，但可能不够精细")
    
    print("\n  2. 形态学骨架化:")
    print("     - 迭代腐蚀和开运算")
    print("     - 更精确，但计算量大")
    
    # 可视化
    fig = plt.figure(figsize=(16, 8))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(dist, cmap='jet')
    plt.title('距离变换')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(skeleton1, cmap='gray')
    plt.title('骨架 (距离阈值法)')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    # 叠加显示
    overlay1 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    overlay1[skeleton1 > 0] = [0, 0, 255]
    plt.imshow(cv2.cvtColor(overlay1, cv2.COLOR_BGR2RGB))
    plt.title('骨架叠加 (红色)')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(skeleton2, cmap='gray')
    plt.title('骨架 (形态学法)')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    # 3D可视化距离变换
    from mpl_toolkits.mplot3d import Axes3D
    ax = fig.add_subplot(2, 3, 6, projection='3d')
    x = np.arange(0, dist.shape[1], 5)
    y = np.arange(0, dist.shape[0], 5)
    X, Y = np.meshgrid(x, y)
    Z = dist[::5, ::5]
    ax.plot_surface(X, Y, Z, cmap='jet')
    ax.set_title('距离变换 3D视图')
    
    plt.tight_layout()
    plt.savefig('skeleton_extraction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'skeleton_extraction.png'")


def watershed_segmentation():
    """
    应用2: 分水岭分割
    使用距离变换改进分水岭算法，分离粘连物体
    """
    print("\n" + "="*70)
    print("应用2: 分水岭分割 - 分离粘连物体")
    print("="*70)
    
    # 创建粘连的圆形物体
    # 关键：圆心距离要小于直径但大于半径，这样才能"粘连但不完全重叠"
    # 半径=50，直径=100，圆心距离设为60-70可以产生粘连效果
    img = np.zeros((300, 400), dtype=np.uint8)
    cv2.circle(img, (100, 150), 50, 255, -1)
    cv2.circle(img, (160, 150), 50, 255, -1)  # 距离60，轻微粘连
    cv2.circle(img, (240, 150), 50, 255, -1)
    cv2.circle(img, (300, 150), 50, 255, -1)  # 距离60，轻微粘连
    
    print("\n步骤1: 距离变换")
    # 距离变换
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    print(f"  - 最大距离: {dist.max():.2f}")
    
    print("\n步骤2: 寻找确定的前景区域")
    # 阈值化得到确定的前景
    # 关键：使用较高的阈值（0.5-0.7）来确保每个圆心都产生独立的种子点
    # 粘连区域的距离值较小，圆心区域的距离值最大
    
    # 调试：测试不同阈值下的种子点数量
    print("  - 测试不同阈值:")
    for test_ratio in [1.0, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]:
        _, test_fg = cv2.threshold(dist, test_ratio * dist.max(), 255, cv2.THRESH_BINARY)
        test_labels, _ = cv2.connectedComponents(test_fg.astype(np.uint8))
        print(f"    阈值={test_ratio:.1f} (={test_ratio * dist.max():.1f}): {test_labels - 1}个种子点")
    
    # 使用0.5作为阈值，在圆心处产生种子点
    _, sure_fg = cv2.threshold(dist, 0.7 * dist.max(), 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    
    print("\n步骤3: 寻找确定的背景区域")
    # 膨胀得到确定的背景
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(img, kernel, iterations=3)
    
    print("\n步骤4: 寻找未知区域")
    # 未知区域 = 背景 - 前景
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    print("\n步骤5: 标记前景区域")
    # 连通域标记
    num_labels, markers = cv2.connectedComponents(sure_fg)
    print(f"  - 检测到 {num_labels - 1} 个前景区域（种子点）")
    
    # 背景标记为1，未知区域为0
    markers = markers + 1
    markers[unknown == 255] = 0
    
    print("\n步骤6: 应用分水岭算法")
    # 分水岭算法需要3通道图像
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # 保存markers的副本用于可视化
    markers_vis = markers.copy()
    
    # 应用分水岭算法
    markers = cv2.watershed(img_color, markers)
    
    # 创建分割结果可视化
    # 方法1: 显示边界
    result_boundary = img_color.copy()
    result_boundary[markers == -1] = [0, 0, 255]  # 边界标记为红色
    
    # 方法2: 为每个区域分配不同颜色
    result_colored = np.zeros_like(img_color)
    np.random.seed(42)
    colors = np.random.randint(0, 255, (num_labels + 2, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # 背景为黑色
    
    for label in range(2, num_labels + 1):  # 跳过背景(1)和边界(-1)
        result_colored[markers == label] = colors[label]
    
    # 叠加边界
    result_colored[markers == -1] = [255, 255, 255]  # 边界为白色
    
    print("\n分水岭算法原理:")
    print("  1. 将距离变换图像看作地形图")
    print("  2. 距离值大的地方是山峰")
    print("  3. 从标记点开始'注水'")
    print("  4. 不同区域的水汇合处即为分割边界")
    
    # 统计分割出的物体数量
    num_objects = num_labels - 1  # 减去背景
    print(f"\n检测到 {num_objects} 个独立物体")
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    
    plt.subplot(3, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('1. 原始图像\n(4个粘连圆形)')
    plt.axis('off')
    
    plt.subplot(3, 3, 2)
    plt.imshow(dist, cmap='jet')
    plt.title('2. 距离变换\n(亮=远离边界)')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(3, 3, 3)
    plt.imshow(sure_fg, cmap='gray')
    plt.title(f'3. 确定前景\n({num_objects}个种子点)')
    plt.axis('off')
    
    plt.subplot(3, 3, 4)
    plt.imshow(sure_bg, cmap='gray')
    plt.title('4. 确定背景\n(膨胀后)')
    plt.axis('off')
    
    plt.subplot(3, 3, 5)
    plt.imshow(unknown, cmap='gray')
    plt.title('5. 未知区域\n(需要分割)')
    plt.axis('off')
    
    plt.subplot(3, 3, 6)
    # 显示标记图（分水岭前）
    plt.imshow(markers_vis, cmap='nipy_spectral')
    plt.title('6. 标记图\n(不同颜色=不同种子)')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(3, 3, 7)
    plt.imshow(cv2.cvtColor(result_boundary, cv2.COLOR_BGR2RGB))
    plt.title('7. 分水岭结果\n(红色=边界)')
    plt.axis('off')
    
    plt.subplot(3, 3, 8)
    plt.imshow(cv2.cvtColor(result_colored, cv2.COLOR_BGR2RGB))
    plt.title(f'8. 分割区域\n({num_objects}个物体)')
    plt.axis('off')
    
    plt.subplot(3, 3, 9)
    # 统计信息
    stats_text = "分割结果\n\n"
    stats_text += f"检测到的物体: {num_objects}个\n\n"
    stats_text += "关键参数:\n"
    stats_text += f"  前景阈值: {0.5 * dist.max():.1f}\n"
    stats_text += f"  (距离最大值的50%)\n\n"
    stats_text += "原理:\n"
    stats_text += "  距离变换找到物体中心\n"
    stats_text += "  分水岭算法分离边界"
    plt.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center')
    plt.title('9. 统计信息')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('watershed_segmentation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("结果图已保存为 'watershed_segmentation.png'")


def main():
    """
    主函数：运行所有示例
    """
    print("=" * 70)
    print("距离变换教学Demo")
    print("=" * 70)
    print("\n距离变换是图像处理中的重要技术")
    print("主要应用:")
    print("  1. 骨架提取")
    print("  2. 形状分析")
    print("  3. 分水岭分割")
    print("  4. 形态学操作")
    
    # 1. 基础距离变换
    basic_distance_transform()
    
    # 2. 距离度量对比
    distance_metrics_comparison()
    
    # 3. 骨架提取
    skeleton_extraction()
    
    # 4. 分水岭分割
    watershed_segmentation()
    
    print("\n" + "=" * 70)
    print("Demo运行完成！所有结果图已保存。")
    print("=" * 70)
    print("\n关键要点:")
    print("  1. 距离变换计算每个前景像素到背景的距离")
    print("  2. 不同距离度量适用于不同场景")
    print("  3. 距离变换是许多高级算法的基础")
    print("  4. 结合分水岭算法可以分离粘连物体")


if __name__ == "__main__":
    main()
