"""
距离变换高级应用Demo
====================

本示例展示距离变换的实际应用场景：
1. 圆形检测与测量
2. 文字笔画宽度分析
3. 路径规划
4. 形状匹配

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


def circle_detection_and_measurement():
    """
    应用1: 圆形检测与半径测量
    使用距离变换精确测量圆形物体的半径
    """
    print("\n" + "="*70)
    print("应用1: 圆形检测与半径测量")
    print("="*70)
    
    # 创建包含不同大小圆形的图像
    img = np.zeros((400, 600), dtype=np.uint8)
    circles_info = [
        (150, 150, 50),   # (x, y, radius)
        (400, 150, 70),
        (150, 300, 40),
        (450, 300, 60),
    ]
    
    for x, y, r in circles_info:
        cv2.circle(img, (x, y), r, 255, -1)
    
    print("\n步骤1: 距离变换")
    # 距离变换
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    
    print("\n步骤2: 寻找局部最大值 (圆心)")
    # 使用形态学膨胀找局部最大值
    kernel = np.ones((15, 15), np.uint8)
    dilated = cv2.dilate(dist, kernel)
    
    # 局部最大值点即为圆心
    local_max = (dist == dilated) & (dist > 0)
    
    # 找到圆心坐标和半径
    centers = np.argwhere(local_max)
    
    print("\n步骤3: 测量半径")
    detected_circles = []
    for y, x in centers:
        radius = dist[y, x]
        detected_circles.append((x, y, radius))
        print(f"  - 圆心: ({x}, {y}), 半径: {radius:.1f}")
    
    # 可视化
    fig = plt.figure(figsize=(16, 8))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(dist, cmap='jet')
    plt.title('距离变换\n(亮度=距离)')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(local_max, cmap='gray')
    plt.title('局部最大值\n(圆心位置)')
    plt.axis('off')
    
    # 绘制检测结果
    plt.subplot(2, 3, 4)
    result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x, y, r in detected_circles:
        cv2.circle(result, (x, y), int(r), (0, 255, 0), 2)
        cv2.circle(result, (x, y), 3, (0, 0, 255), -1)
        cv2.putText(result, f"r={r:.0f}", (x+5, y-5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f'检测结果\n({len(detected_circles)}个圆)')
    plt.axis('off')
    
    # 3D可视化
    plt.subplot(2, 3, 5)
    from mpl_toolkits.mplot3d import Axes3D
    ax = fig.add_subplot(2, 3, 5, projection='3d')
    x = np.arange(0, dist.shape[1], 3)
    y = np.arange(0, dist.shape[0], 3)
    X, Y = np.meshgrid(x, y)
    Z = dist[::3, ::3]
    ax.plot_surface(X, Y, Z, cmap='jet', alpha=0.8)
    ax.set_title('距离变换 3D视图\n(峰值=圆心)')
    
    # 统计信息
    plt.subplot(2, 3, 6)
    stats_text = "检测原理\n\n"
    stats_text += "1. 距离变换后，圆心\n   处距离值最大\n\n"
    stats_text += "2. 距离值 = 圆的半径\n\n"
    stats_text += "3. 寻找局部最大值\n   即可找到所有圆心\n\n"
    stats_text += f"检测到: {len(detected_circles)}个圆"
    plt.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center')
    plt.title('原理说明')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('circle_detection.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'circle_detection.png'")


def stroke_width_analysis():
    """
    应用2: 笔画宽度分析
    分析文字或线条的宽度分布
    """
    print("\n" + "="*70)
    print("应用2: 笔画宽度分析")
    print("="*70)
    
    # 创建包含不同宽度线条的图像
    img = np.zeros((300, 500), dtype=np.uint8)
    
    # 绘制不同宽度的线条
    cv2.line(img, (50, 50), (450, 50), 255, 5)    # 细线
    cv2.line(img, (50, 100), (450, 100), 255, 15)  # 中等
    cv2.line(img, (50, 170), (450, 170), 255, 30)  # 粗线
    
    # 绘制文字
    cv2.putText(img, 'OpenCV', (100, 260), 
                cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 3)
    
    print("\n步骤1: 距离变换")
    # 距离变换
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    
    print("\n步骤2: 分析笔画宽度")
    # 笔画宽度 = 2 * 距离值
    stroke_width = dist * 2
    
    # 统计宽度分布
    widths = stroke_width[img > 0]
    
    print(f"  - 最小宽度: {widths.min():.1f}")
    print(f"  - 最大宽度: {widths.max():.1f}")
    print(f"  - 平均宽度: {widths.mean():.1f}")
    
    # 可视化
    fig = plt.figure(figsize=(16, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像\n(不同宽度的线条)')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(dist, cmap='jet')
    plt.title('距离变换\n(到边缘的距离)')
    plt.colorbar(label='距离值')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(stroke_width, cmap='jet', vmin=0, vmax=30)
    plt.title('笔画宽度\n(距离 × 2)')
    plt.colorbar(label='宽度 (像素)')
    plt.axis('off')
    
    # 宽度分布直方图
    plt.subplot(2, 3, 4)
    plt.hist(widths, bins=50, color='blue', alpha=0.7)
    plt.xlabel('笔画宽度 (像素)')
    plt.ylabel('像素数量')
    plt.title('宽度分布直方图')
    plt.grid(True, alpha=0.3)
    
    # 宽度分类
    plt.subplot(2, 3, 5)
    width_map = np.zeros_like(img, dtype=np.uint8)
    width_map[stroke_width < 10] = 85   # 细线
    width_map[(stroke_width >= 10) & (stroke_width < 20)] = 170  # 中等
    width_map[stroke_width >= 20] = 255  # 粗线
    plt.imshow(width_map, cmap='gray')
    plt.title('宽度分类\n(暗=细, 亮=粗)')
    plt.axis('off')
    
    # 统计信息
    plt.subplot(2, 3, 6)
    thin_pixels = np.sum(stroke_width < 10)
    medium_pixels = np.sum((stroke_width >= 10) & (stroke_width < 20))
    thick_pixels = np.sum(stroke_width >= 20)
    total = thin_pixels + medium_pixels + thick_pixels
    
    stats_text = "笔画宽度统计\n\n"
    stats_text += f"细线 (<10px):\n  {thin_pixels}像素 ({thin_pixels/total*100:.1f}%)\n\n"
    stats_text += f"中等 (10-20px):\n  {medium_pixels}像素 ({medium_pixels/total*100:.1f}%)\n\n"
    stats_text += f"粗线 (>20px):\n  {thick_pixels}像素 ({thick_pixels/total*100:.1f}%)\n\n"
    stats_text += f"平均宽度: {widths.mean():.1f}px"
    plt.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center')
    plt.title('统计信息')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('stroke_width_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'stroke_width_analysis.png'")


def path_planning():
    """
    应用3: 路径规划
    使用距离变换找到远离障碍物的安全路径
    """
    print("\n" + "="*70)
    print("应用3: 路径规划")
    print("="*70)
    
    # 创建带障碍物的地图
    img = np.ones((400, 600), dtype=np.uint8) * 255
    
    # 绘制障碍物
    obstacles = [
        (100, 100, 60, 80),   # (x, y, w, h)
        (300, 50, 80, 100),
        (200, 250, 100, 120),
        (450, 200, 80, 150),
    ]
    
    for x, y, w, h in obstacles:
        cv2.rectangle(img, (x, y), (x+w, y+h), 0, -1)
    
    # 起点和终点
    start = (50, 50)
    end = (550, 350)
    
    print("\n步骤1: 距离变换 (计算到障碍物的距离)")
    # 距离变换 (白色区域到黑色障碍物的距离)
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    
    print("\n步骤2: 创建代价地图")
    # 距离越大越安全，代价越小
    # 使用倒数作为代价
    cost_map = 1.0 / (dist + 1)
    
    print("\n步骤3: 寻找路径")
    # 简化的路径规划：沿着距离变换的梯度方向
    # 实际应用中可以使用A*或Dijkstra算法
    
    # 这里使用简单的贪心策略：每步选择周围距离最大的点
    path = [start]
    current = start
    
    for _ in range(1000):  # 最多1000步
        if np.linalg.norm(np.array(current) - np.array(end)) < 20:
            path.append(end)
            break
        
        # 搜索周围8个方向
        best_next = current
        best_score = -1
        
        for dx in [-10, 0, 10]:
            for dy in [-10, 0, 10]:
                if dx == 0 and dy == 0:
                    continue
                
                next_x = current[0] + dx
                next_y = current[1] + dy
                
                # 边界检查
                if next_x < 0 or next_x >= 600 or next_y < 0 or next_y >= 400:
                    continue
                
                # 计算得分：距离障碍物远 + 靠近目标
                dist_to_obstacle = dist[next_y, next_x]
                dist_to_goal = -np.linalg.norm(np.array((next_x, next_y)) - np.array(end))
                score = dist_to_obstacle * 0.5 + dist_to_goal * 0.1
                
                if score > best_score:
                    best_score = score
                    best_next = (next_x, next_y)
        
        if best_next == current:
            break
        
        path.append(best_next)
        current = best_next
    
    print(f"  - 路径长度: {len(path)}个点")
    
    # 可视化
    fig = plt.figure(figsize=(16, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.plot(start[0], start[1], 'go', markersize=10, label='起点')
    plt.plot(end[0], end[1], 'ro', markersize=10, label='终点')
    plt.title('地图\n(黑色=障碍物)')
    plt.legend()
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(dist, cmap='jet')
    plt.colorbar(label='距离值')
    plt.title('距离变换\n(亮=远离障碍物)')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(cost_map, cmap='jet_r')
    plt.colorbar(label='代价')
    plt.title('代价地图\n(暗=低代价)')
    plt.axis('off')
    
    # 绘制路径
    plt.subplot(2, 3, 4)
    result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # 绘制路径
    for i in range(len(path) - 1):
        cv2.line(result, path[i], path[i+1], (0, 255, 0), 2)
    
    # 标记起点和终点
    cv2.circle(result, start, 8, (0, 255, 0), -1)
    cv2.circle(result, end, 8, (0, 0, 255), -1)
    
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title('规划路径\n(绿色线)')
    plt.axis('off')
    
    # 叠加在距离图上
    plt.subplot(2, 3, 5)
    plt.imshow(dist, cmap='jet', alpha=0.7)
    path_array = np.array(path)
    plt.plot(path_array[:, 0], path_array[:, 1], 'w-', linewidth=3, label='路径')
    plt.plot(start[0], start[1], 'go', markersize=10, label='起点')
    plt.plot(end[0], end[1], 'ro', markersize=10, label='终点')
    plt.title('路径叠加\n(沿高距离值区域)')
    plt.legend()
    plt.axis('off')
    
    # 统计信息
    plt.subplot(2, 3, 6)
    # 计算路径的平均安全距离
    path_distances = [dist[p[1], p[0]] for p in path]
    avg_safety = np.mean(path_distances)
    min_safety = np.min(path_distances)
    
    stats_text = "路径规划结果\n\n"
    stats_text += f"路径点数: {len(path)}\n\n"
    stats_text += f"平均安全距离:\n  {avg_safety:.1f} 像素\n\n"
    stats_text += f"最小安全距离:\n  {min_safety:.1f} 像素\n\n"
    stats_text += "策略:\n"
    stats_text += "  优先选择远离\n  障碍物的路径"
    plt.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center')
    plt.title('统计信息')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('path_planning.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'path_planning.png'")


def shape_thinning():
    """
    应用4: 形状细化
    使用距离变换进行形状细化，保留拓扑结构
    """
    print("\n" + "="*70)
    print("应用4: 形状细化")
    print("="*70)
    
    # 创建复杂形状
    img = np.zeros((300, 400), dtype=np.uint8)
    
    # 绘制字母 "A"
    points = np.array([
        [150, 250], [200, 100], [250, 250],  # 外轮廓
        [180, 200], [220, 200], [210, 170], [190, 170]  # 内部
    ], np.int32)
    cv2.fillPoly(img, [points[:3]], 255)
    
    # 绘制圆环
    cv2.circle(img, (320, 150), 60, 255, -1)
    cv2.circle(img, (320, 150), 30, 0, -1)
    
    print("\n步骤1: 距离变换")
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    
    print("\n步骤2: 形态学细化")
    # 使用Zhang-Suen细化算法
    thinned = img.copy()
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    
    done = False
    iteration = 0
    while not done:
        eroded = cv2.erode(thinned, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(thinned, temp)
        thinned = cv2.subtract(thinned, temp)
        
        done = (cv2.countNonZero(temp) == 0)
        iteration += 1
        if iteration > 100:  # 防止无限循环
            break
    
    print(f"  - 迭代次数: {iteration}")
    
    print("\n步骤3: 基于距离变换的骨架")
    # 使用距离变换的局部最大值
    _, skeleton = cv2.threshold(dist, dist.max() * 0.3, 255, cv2.THRESH_BINARY)
    skeleton = skeleton.astype(np.uint8)
    
    # 进一步细化
    skeleton = cv2.morphologyEx(skeleton, cv2.MORPH_OPEN, 
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    
    # 可视化
    fig = plt.figure(figsize=(16, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始形状')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(dist, cmap='jet')
    plt.title('距离变换')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(thinned, cmap='gray')
    plt.title(f'形态学细化\n({iteration}次迭代)')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(skeleton, cmap='gray')
    plt.title('距离变换骨架')
    plt.axis('off')
    
    # 叠加对比
    plt.subplot(2, 3, 5)
    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    overlay[thinned > 0] = [0, 255, 0]
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title('形态学细化叠加\n(绿色)')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    overlay2 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    overlay2[skeleton > 0] = [255, 0, 0]
    plt.imshow(cv2.cvtColor(overlay2, cv2.COLOR_BGR2RGB))
    plt.title('距离骨架叠加\n(红色)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('shape_thinning.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'shape_thinning.png'")


def main():
    """
    主函数：运行所有高级应用示例
    """
    print("=" * 70)
    print("距离变换高级应用Demo")
    print("=" * 70)
    
    # 1. 圆形检测与测量
    circle_detection_and_measurement()
    
    # 2. 笔画宽度分析
    stroke_width_analysis()
    
    # 3. 路径规划
    path_planning()
    
    # 4. 形状细化
    shape_thinning()
    
    print("\n" + "=" * 70)
    print("高级应用Demo运行完成！")
    print("=" * 70)
    print("\n距离变换的实际应用:")
    print("  1. 圆形检测 - 质量控制、零件检测")
    print("  2. 笔画分析 - OCR、字体识别")
    print("  3. 路径规划 - 机器人导航、游戏AI")
    print("  4. 形状细化 - 特征提取、模式识别")


if __name__ == "__main__":
    main()
