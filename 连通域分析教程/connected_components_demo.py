"""
连通域分析教学Demo
作者：OpenCV学习示例
功能：演示连通域分析算法的使用和原理
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import Rectangle

# 设置matplotlib支持中文显示
# 根据操作系统选择合适的中文字体
import platform
system = platform.system()
if system == 'Darwin':  # macOS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'STHeiti']
elif system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
else:  # Linux
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Droid Sans Fallback', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def basic_connected_components():
    """
    基础连通域分析示例
    """
    print("\n=== 基础连通域分析 ===")
    
    # 创建或读取二值图像
    binary_img = create_binary_test_image()
    
    # 方法1：cv2.connectedComponents (返回标签图)
    # 参数：
    # - binary_img: 输入二值图像（0和255）
    # - connectivity: 连通性（4或8）
    num_labels, labels = cv2.connectedComponents(binary_img, connectivity=8)
    
    print(f"检测到的连通域数量（包含背景）: {num_labels}")
    print(f"实际物体数量: {num_labels - 1}")
    
    # 为每个连通域分配不同的颜色
    colored_labels = colorize_labels(labels, num_labels)
    
    # 显示结果
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(binary_img, cmap='gray')
    plt.title('原始二值图像')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(labels, cmap='nipy_spectral')
    plt.title(f'标签图 ({num_labels}个区域)')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(colored_labels)
    plt.title('彩色连通域')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('connected_components_basic.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("基础结果图已保存为 'connected_components_basic.png'")
    
    return labels, num_labels


def connected_components_with_stats():
    """
    带统计信息的连通域分析
    """
    print("\n=== 连通域统计分析 ===")
    
    # 创建测试图像
    binary_img = create_binary_test_image()
    
    # 方法2：cv2.connectedComponentsWithStats (返回标签图和统计信息)
    # 返回值：
    # - num_labels: 连通域数量
    # - labels: 标签图
    # - stats: 统计信息 [x, y, width, height, area]
    # - centroids: 质心坐标 [cx, cy]
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_img, connectivity=8
    )
    
    # 创建彩色输出图像
    output = cv2.cvtColor(binary_img, cv2.COLOR_GRAY2BGR)
    
    print(f"\n连通域详细信息：")
    print("-" * 80)
    print(f"{'ID':<5} {'左上角(x,y)':<15} {'宽度':<8} {'高度':<8} {'面积':<10} {'质心(x,y)'}")
    print("-" * 80)
    
    # 遍历每个连通域（跳过背景，索引0）
    for i in range(1, num_labels):
        # 获取统计信息
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        
        # 获取质心
        cx, cy = centroids[i]
        
        print(f"{i:<5} ({x:>3},{y:>3}){' '*6} {w:<8} {h:<8} {area:<10} ({cx:.1f}, {cy:.1f})")
        
        # 在图像上绘制边界框
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # 绘制质心
        cv2.circle(output, (int(cx), int(cy)), 5, (0, 0, 255), -1)
        
        # 添加标签
        cv2.putText(output, f"#{i}", (x, y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    
    # 显示结果
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(binary_img, cmap='gray')
    plt.title('原始二值图像')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    plt.title('连通域分析结果\n(绿框=边界框, 红点=质心)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('connected_components_stats.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n统计结果图已保存为 'connected_components_stats.png'")
    
    return num_labels, labels, stats, centroids


def connectivity_comparison():
    """
    对比4连通和8连通的区别
    """
    print("\n=== 4连通 vs 8连通对比 ===")
    
    # 创建特殊的测试图像（展示连通性差异）
    img = create_connectivity_test_image()
    
    # 4连通分析
    num_labels_4, labels_4 = cv2.connectedComponents(img, connectivity=4)
    
    # 8连通分析
    num_labels_8, labels_8 = cv2.connectedComponents(img, connectivity=8)
    
    # 可视化
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    colored_4 = colorize_labels(labels_4, num_labels_4)
    plt.imshow(colored_4)
    plt.title(f'4连通\n检测到 {num_labels_4-1} 个物体')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    colored_8 = colorize_labels(labels_8, num_labels_8)
    plt.imshow(colored_8)
    plt.title(f'8连通\n检测到 {num_labels_8-1} 个物体')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('connectivity_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"4连通检测到: {num_labels_4-1} 个物体")
    print(f"8连通检测到: {num_labels_8-1} 个物体")
    print("对比图已保存为 'connectivity_comparison.png'")


def filter_by_area():
    """
    根据面积过滤连通域（去除噪声）
    """
    print("\n=== 基于面积的连通域过滤 ===")
    
    # 创建带噪声的图像
    img = create_noisy_binary_image()
    
    # 连通域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        img, connectivity=8
    )
    
    # 设置面积阈值
    min_area = 100  # 最小面积
    max_area = 10000  # 最大面积
    
    # 创建过滤后的图像
    filtered_img = np.zeros_like(img)
    
    print(f"\n面积过滤阈值: {min_area} <= 面积 <= {max_area}")
    print(f"过滤前连通域数量: {num_labels - 1}")
    
    kept_count = 0
    removed_count = 0
    
    # 遍历每个连通域（跳过背景）
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        
        # 保留符合面积条件的连通域
        if min_area <= area <= max_area:
            filtered_img[labels == i] = 255
            kept_count += 1
        else:
            removed_count += 1
    
    print(f"保留的连通域: {kept_count}")
    print(f"移除的连通域: {removed_count}")
    
    # 显示结果
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title(f'原始图像\n({num_labels-1}个连通域)')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    colored = colorize_labels(labels, num_labels)
    plt.imshow(colored)
    plt.title('所有连通域（彩色）')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(filtered_img, cmap='gray')
    plt.title(f'过滤后\n({kept_count}个连通域)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('connected_components_filter.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("过滤结果图已保存为 'connected_components_filter.png'")


def extract_largest_component():
    """
    提取最大的连通域
    """
    print("\n=== 提取最大连通域 ===")
    
    # 创建测试图像
    img = create_binary_test_image()
    
    # 连通域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        img, connectivity=8
    )
    
    # 找到最大的连通域（排除背景）
    # stats[:, cv2.CC_STAT_AREA] 获取所有面积
    areas = stats[1:, cv2.CC_STAT_AREA]  # 跳过背景
    largest_label = np.argmax(areas) + 1  # +1因为跳过了背景
    
    # 创建只包含最大连通域的图像
    largest_component = np.zeros_like(img)
    largest_component[labels == largest_label] = 255
    
    print(f"最大连通域标签: {largest_label}")
    print(f"最大连通域面积: {stats[largest_label, cv2.CC_STAT_AREA]}")
    
    # 显示结果
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    colored = colorize_labels(labels, num_labels)
    plt.imshow(colored)
    plt.title(f'所有连通域 ({num_labels-1}个)')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(largest_component, cmap='gray')
    plt.title(f'最大连通域\n(面积={stats[largest_label, cv2.CC_STAT_AREA]})')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('largest_component.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("最大连通域图已保存为 'largest_component.png'")


def real_world_example():
    """
    实际应用示例：字符分割
    """
    print("\n=== 实际应用：字符分割 ===")
    
    # 创建包含文字的图像
    img = create_text_image()
    
    # 二值化
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 连通域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    
    # 创建彩色输出
    output = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # 按x坐标排序（从左到右）
    components = []
    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        
        # 过滤太小的噪声
        if area > 50:
            components.append((x, y, w, h, i))
    
    # 按x坐标排序
    components.sort(key=lambda c: c[0])
    
    print(f"检测到 {len(components)} 个字符")
    
    # 提取每个字符
    char_images = []
    for idx, (x, y, w, h, label) in enumerate(components):
        # 绘制边界框
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(output, str(idx+1), (x, y-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # 提取单个字符
        char_mask = (labels == label).astype(np.uint8) * 255
        char_images.append(char_mask)
    
    # 显示结果
    fig = plt.figure(figsize=(16, 8))
    
    # 原始图像和检测结果
    plt.subplot(2, 4, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像')
    plt.axis('off')
    
    plt.subplot(2, 4, 2)
    plt.imshow(binary, cmap='gray')
    plt.title('二值化')
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    plt.title(f'字符分割 ({len(components)}个)')
    plt.axis('off')
    
    plt.subplot(2, 4, 4)
    colored = colorize_labels(labels, num_labels)
    plt.imshow(colored)
    plt.title('连通域可视化')
    plt.axis('off')
    
    # 显示前4个提取的字符
    for i in range(min(4, len(char_images))):
        plt.subplot(2, 4, 5 + i)
        plt.imshow(char_images[i], cmap='gray')
        plt.title(f'字符 {i+1}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('character_segmentation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("字符分割结果已保存为 'character_segmentation.png'")


def create_binary_test_image():
    """
    创建二值测试图像
    """
    img = np.zeros((300, 400), dtype=np.uint8)
    
    # 绘制不同大小和形状的物体
    cv2.rectangle(img, (50, 50), (120, 120), 255, -1)
    cv2.circle(img, (250, 80), 40, 255, -1)
    cv2.rectangle(img, (80, 180), (180, 250), 255, -1)
    cv2.circle(img, (320, 200), 30, 255, -1)
    
    # 添加一个小的噪声点
    cv2.circle(img, (350, 50), 5, 255, -1)
    
    return img


def create_connectivity_test_image():
    """
    创建用于测试连通性的图像（对角连接）
    """
    img = np.zeros((200, 200), dtype=np.uint8)
    
    # 创建对角连接的像素（8连通会连接，4连通不会）
    positions = [(50, 50), (51, 51), (52, 52), (53, 53), (54, 54)]
    for x, y in positions:
        img[y:y+10, x:x+10] = 255
    
    # 创建水平连接的像素（4连通和8连通都会连接）
    for x in range(120, 180, 10):
        img[50:60, x:x+8] = 255
    
    # 创建分离的物体
    cv2.rectangle(img, (50, 120), (90, 160), 255, -1)
    cv2.rectangle(img, (110, 120), (150, 160), 255, -1)
    
    return img


def create_noisy_binary_image():
    """
    创建带噪声的二值图像
    """
    img = np.zeros((300, 400), dtype=np.uint8)
    
    # 主要物体
    cv2.rectangle(img, (50, 50), (150, 150), 255, -1)
    cv2.circle(img, (280, 100), 50, 255, -1)
    cv2.rectangle(img, (100, 200), (300, 280), 255, -1)
    
    # 添加随机噪声点
    np.random.seed(42)
    for _ in range(50):
        x = np.random.randint(0, 400)
        y = np.random.randint(0, 300)
        size = np.random.randint(1, 5)
        cv2.circle(img, (x, y), size, 255, -1)
    
    return img


def create_text_image():
    """
    创建包含文字的图像
    """
    img = np.ones((100, 400), dtype=np.uint8) * 255
    
    # 绘制文字
    cv2.putText(img, 'OPENCV', (20, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 3)
    
    return img


def colorize_labels(labels, num_labels):
    """
    为标签图分配随机颜色
    """
    # 创建随机颜色映射
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(num_labels, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # 背景设为黑色
    
    # 应用颜色
    colored = colors[labels]
    
    return colored


def visualize_algorithm_steps():
    """
    可视化连通域分析算法步骤
    """
    print("\n=== 连通域分析算法步骤可视化 ===")
    
    # 创建简单的示例
    img = np.zeros((100, 150), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (50, 50), 255, -1)
    cv2.rectangle(img, (80, 30), (120, 70), 255, -1)
    cv2.circle(img, (110, 85), 10, 255, -1)
    
    # 步骤1：输入二值图像
    step1 = img.copy()
    
    # 步骤2：扫描并标记
    num_labels, labels = cv2.connectedComponents(img, connectivity=8)
    
    # 步骤3：统计信息
    num_labels_s, labels_s, stats, centroids = cv2.connectedComponentsWithStats(
        img, connectivity=8
    )
    
    # 步骤4：可视化结果
    colored = colorize_labels(labels, num_labels)
    
    # 步骤5：添加标注
    output = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[i]
        
        cv2.rectangle(output, (x, y), (x+w, y+h), (0, 255, 0), 1)
        cv2.circle(output, (int(cx), int(cy)), 3, (0, 0, 255), -1)
    
    # 显示所有步骤
    plt.figure(figsize=(16, 8))
    
    plt.subplot(2, 3, 1)
    plt.imshow(step1, cmap='gray')
    plt.title('步骤1: 输入二值图像')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(labels, cmap='nipy_spectral')
    plt.title('步骤2: 标签分配')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(colored)
    plt.title('步骤3: 彩色可视化')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    # 显示标签值
    label_text = f"标签矩阵示例:\n{labels[20:30, 20:35]}"
    plt.text(0.1, 0.5, label_text, fontsize=10)
    plt.title('步骤4: 标签矩阵')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    # 显示统计信息
    stats_text = "统计信息:\n"
    for i in range(1, min(4, num_labels)):
        stats_text += f"区域{i}: 面积={stats[i, cv2.CC_STAT_AREA]}\n"
    plt.text(0.1, 0.5, stats_text, fontsize=10)
    plt.title('步骤5: 统计计算')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    plt.title('步骤6: 最终结果\n(绿框+红点质心)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('algorithm_steps.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("算法步骤图已保存为 'algorithm_steps.png'")


def main():
    """
    主函数：运行所有示例
    """
    print("=" * 80)
    print("连通域分析教学Demo")
    print("=" * 80)
    
    # 1. 基础连通域分析
    basic_connected_components()
    
    # 2. 带统计信息的分析
    connected_components_with_stats()
    
    # 3. 连通性对比
    connectivity_comparison()
    
    # 4. 面积过滤
    filter_by_area()
    
    # 5. 提取最大连通域
    extract_largest_component()
    
    # 6. 算法步骤可视化
    visualize_algorithm_steps()
    
    # 7. 实际应用示例
    real_world_example()
    
    print("\n" + "=" * 80)
    print("Demo运行完成！所有结果图已保存。")
    print("=" * 80)


if __name__ == "__main__":
    main()
