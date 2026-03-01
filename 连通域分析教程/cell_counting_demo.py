"""
细胞计数与分析 - 连通域分析应用示例
===========================================

应用场景：
    在显微镜下拍摄的细胞图像中，自动统计细胞数量、测量细胞大小、分析细胞形态

数据流分析：
    原始显微图像 → 灰度转换 → 高斯模糊去噪 → 自适应阈值二值化 
    → 形态学操作 → 连通域分析 → 特征过滤 → 统计结果

原理说明：
    1. 细胞在显微镜下呈现为独立的亮色或暗色区域
    2. 每个细胞形成一个独立的连通域
    3. 细胞之间通常有明显的间隙（背景）
    4. 通过面积、形状特征可以过滤噪声和粘连细胞

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

# 设置matplotlib支持中文显示
# 根据操作系统选择合适的中文字体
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


def put_chinese_text(img, text, position, font_size=20, color=(255, 0, 0)):
    """
    在OpenCV图像上绘制中文文本
    
    参数:
        img: OpenCV图像 (BGR格式)
        text: 要绘制的中文文本
        position: 文本位置 (x, y)
        font_size: 字体大小
        color: 文本颜色 (BGR格式)
    
    返回:
        绘制了文本的图像
    """
    # 将OpenCV图像转换为PIL图像
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # 尝试加载中文字体
    try:
        font = ImageFont.truetype(CHINESE_FONT_PATH, font_size)
    except:
        # 如果加载失败，尝试其他常见字体路径
        try:
            if system == 'Darwin':
                font = ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc', font_size)
            elif system == 'Windows':
                font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', font_size)
            else:
                font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', font_size)
        except:
            # 如果还是失败，使用默认字体
            font = ImageFont.load_default()
    
    # 转换颜色从BGR到RGB
    color_rgb = (color[2], color[1], color[0])
    
    # 绘制文本
    draw.text(position, text, font=font, fill=color_rgb)
    
    # 转换回OpenCV格式
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    return img_cv


def create_synthetic_cell_image():
    """
    创建合成的细胞图像用于演示
    
    返回:
        numpy.ndarray: 合成的细胞显微图像
    
    数据流: 空白画布 → 绘制圆形细胞 → 添加噪声 → 返回图像
    """
    # 创建白色背景 (模拟显微镜视野)
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # 绘制多个圆形细胞 (模拟真实细胞)
    # 参数说明: (图像, 中心坐标, 半径, 颜色BGR, 填充=-1)
    cells_positions = [
        (100, 100, 25),  # (x, y, radius)
        (200, 120, 30),
        (320, 100, 28),
        (450, 130, 26),
        (150, 250, 32),
        (300, 270, 29),
        (480, 250, 27),
        (100, 350, 31),
        (250, 360, 25),
        (420, 340, 30),
    ]
    
    for x, y, r in cells_positions:
        # 绘制细胞主体 (深灰色)
        cv2.circle(img, (x, y), r, (120, 120, 120), -1)
        # 绘制细胞核 (更深的颜色)
        cv2.circle(img, (x, y), r//2, (80, 80, 80), -1)
    
    # 添加一些小的噪声点 (模拟显微镜噪声)
    for _ in range(20):
        x = np.random.randint(0, 600)
        y = np.random.randint(0, 400)
        cv2.circle(img, (x, y), 2, (150, 150, 150), -1)
    
    # 添加高斯噪声 (模拟成像噪声)
    noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
    img = cv2.add(img, noise)
    
    return img


def calculate_circularity(labels, label_id):
    """
    计算连通域的圆度 (用于判断细胞形状规则性)
    
    参数:
        labels: 标签图 (每个像素的值表示其所属的连通域ID)
        label_id: 要计算的连通域ID
    
    返回:
        float: 圆度值 (0-1之间，1表示完美的圆)
    
    原理:
        圆度 = 4π × 面积 / 周长²
        完美的圆的圆度为1，越不规则圆度越小
    
    数据流: 提取单个连通域 → 查找轮廓 → 计算面积和周长 → 计算圆度
    """
    # 提取单个连通域的掩码
    mask = (labels == label_id).astype(np.uint8) * 255
    
    # 查找轮廓
    # 参数说明:
    #   - cv2.RETR_EXTERNAL: 只检测外轮廓
    #   - cv2.CHAIN_APPROX_SIMPLE: 压缩轮廓，节省内存
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, 
                                   cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return 0
    
    contour = contours[0]
    
    # 计算面积
    area = cv2.contourArea(contour)
    
    # 计算周长
    # 参数True表示轮廓是闭合的
    perimeter = cv2.arcLength(contour, True)
    
    if perimeter == 0:
        return 0
    
    # 计算圆度
    # 公式: 4π × 面积 / 周长²
    circularity = 4 * np.pi * area / (perimeter ** 2)
    
    return circularity


def count_cells(microscope_image, show_steps=True):
    """
    细胞计数主函数
    
    参数:
        microscope_image: 显微镜图像 (BGR格式)
        show_steps: 是否显示处理步骤
    
    返回:
        tuple: (细胞数量, 细胞信息列表)
    
    数据流详解:
        1. 彩色图像 → 灰度图 (降维，简化处理)
        2. 灰度图 → 高斯模糊 (去除噪声)
        3. 模糊图 → 二值图 (分离前景和背景)
        4. 二值图 → 形态学处理 (去除小噪声，填充空洞)
        5. 处理后的二值图 → 连通域分析 (识别每个细胞)
        6. 连通域 → 特征过滤 (排除噪声和异常)
        7. 过滤后的连通域 → 统计结果
    """
    print("\n" + "="*60)
    print("细胞计数与分析")
    print("="*60)
    
    # ========== 步骤1: 转换为灰度图 ==========
    # 原理: 细胞形态分析不需要颜色信息，灰度图可以简化处理
    # 数据变化: (H, W, 3) → (H, W)
    gray = cv2.cvtColor(microscope_image, cv2.COLOR_BGR2GRAY)
    print("\n步骤1: 灰度转换")
    print(f"  - 输入图像形状: {microscope_image.shape}")
    print(f"  - 灰度图形状: {gray.shape}")
    
    # ========== 步骤2: 高斯模糊去噪 ==========
    # 原理: 显微镜图像通常有噪声，高斯模糊可以平滑图像
    # 参数说明:
    #   - (5, 5): 高斯核大小，必须是奇数
    #   - 0: 标准差，0表示自动计算
    # 数据变化: 像素值被周围像素的加权平均替代
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    print("\n步骤2: 高斯模糊去噪")
    print(f"  - 高斯核大小: 5×5")
    print(f"  - 效果: 平滑图像，减少噪声干扰")
    
    # ========== 步骤3: 二值化 ==========
    # 对于渐变的灰色细胞，自适应阈值效果不好，改用Otsu全局阈值
    # 
    # 图像特征分析:
    #   - 背景: 白色 (255)
    #   - 细胞: 深灰色 (80-120)，有渐变
    #   - 问题: 自适应阈值只能保留核心，无法保留整个细胞
    # 
    # 解决方案: 使用Otsu自动阈值
    #   - Otsu算法自动计算最佳阈值
    #   - 能够更好地分离前景和背景
    #   - 对于双峰分布的图像效果很好
    # 
    # 参数说明:
    #   - 0: 阈值（Otsu会自动计算，这里的0会被忽略）
    #   - 255: 最大值
    #   - cv2.THRESH_BINARY_INV: 反转二值化（细胞为白色）
    #   - cv2.THRESH_OTSU: 使用Otsu算法自动计算阈值
    _, binary = cv2.threshold(blurred, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # binary = cv2.adaptiveThreshold(
    # blurred, 10, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    # cv2.THRESH_BINARY_INV, 11, 4)
    print("\n步骤3: Otsu自动阈值二值化")
    print(f"  - 方法: Otsu自动阈值（全局）")
    print(f"  - 优点: 能保留完整的细胞区域，不只是核心")
    print(f"  - 前景像素数: {np.sum(binary == 255)}")
    print(f"  - 背景像素数: {np.sum(binary == 0)}")
    print(f"  - 前景占比: {np.sum(binary == 255) / binary.size * 100:.2f}%")
    
    # ========== 步骤4: 形态学操作 ==========
    # 原理: 去除小噪声点，填充细胞内部的小空洞
    kernel = np.ones((3, 3), np.uint8)
    
    # 开运算 = 腐蚀 + 膨胀 (去除小的白色噪声点)
    # 参数说明:
    #   - cv2.MORPH_OPEN: 开运算
    #   - iterations=2: 重复2次，去除小噪声
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # 闭运算 = 膨胀 + 腐蚀 (填充细胞内部的小黑洞)
    # 参数说明:
    #   - cv2.MORPH_CLOSE: 闭运算
    #   - iterations=2: 重复2次，填充空洞
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    print("\n步骤4: 形态学操作")
    print(f"  - 核大小: 3×3")
    print(f"  - 开运算: 去除小噪声点 (2次迭代)")
    print(f"  - 闭运算: 填充细胞内部空洞 (2次迭代)")
    print(f"  - 处理后前景像素数: {np.sum(binary == 255)}")
    print(f"  - 开运算: 去除小噪声点 (2次迭代)")
    print(f"  - 闭运算: 填充细胞内部空洞 (2次迭代)")
    
    # ========== 步骤5: 连通域分析 ==========
    # 原理: 识别二值图中的连通区域，每个区域代表一个潜在的细胞
    # 参数说明:
    #   - binary: 输入二值图像
    #   - connectivity=8: 使用8连通 (包括对角相邻)
    # 返回值:
    #   - num_labels: 连通域数量 (包括背景，所以实际物体数=num_labels-1)
    #   - labels: 标签图 (每个像素的值表示其所属的连通域ID，0表示背景)
    #   - stats: 统计信息矩阵 (每行包含一个连通域的统计信息)
    #   - centroids: 质心坐标 (每个连通域的几何中心)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    print("\n步骤5: 连通域分析")
    print(f"  - 检测到的连通域总数: {num_labels} (包括背景)")
    print(f"  - 潜在细胞数: {num_labels - 1}")
    print(f"  - 连通性: 8连通 (包括对角)")
    
    # 显示所有连通域的面积分布
    if num_labels > 1:
        all_areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)]
        print(f"  - 面积统计: 最小={min(all_areas)}, 最大={max(all_areas)}, 平均={np.mean(all_areas):.1f}")
        print(f"  - 面积中位数: {np.median(all_areas):.1f}")
    
    # ========== 步骤6: 过滤和统计 ==========
    # 原理: 根据细胞的特征(面积、形状)过滤掉噪声和异常
    cells = []
    
    print("\n步骤6: 特征过滤")
    print(f"  {'ID':<5} {'面积':<10} {'长宽比':<10} {'圆度':<10} {'状态'}")
    print("  " + "-"*50)
    
    # 遍历每个连通域 (跳过背景，ID=0)
    for i in range(1, num_labels):
        # 提取统计信息
        area = stats[i, cv2.CC_STAT_AREA]  # 面积 (像素数量)
        w = stats[i, cv2.CC_STAT_WIDTH]    # 宽度
        h = stats[i, cv2.CC_STAT_HEIGHT]   # 高度
        
        # 计算长宽比
        aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
        
        # 计算圆度
        circularity = calculate_circularity(labels, i)
        
        # 过滤条件1: 面积过滤
        # 原理: 细胞有一定的大小范围，太小的是噪声，太大的可能是粘连细胞
        # 阈值说明:
        #   - 100: 最小面积 - 使用Otsu后细胞面积更大，提高阈值去除噪声
        #   - 10000: 最大面积 (排除粘连细胞或异常大的区域)
        # 
        # 参数调整原因:
        #   - Otsu能保留完整细胞，面积会比自适应阈值大很多
        #   - 可以使用更高的min_area(100)来有效过滤噪声
        if area < 100 or area > 10000:
            print(f"  {i:<5} {area:<10} {aspect_ratio:<10.2f} {circularity:<10.2f} 面积不符 (范围:100-10000)")
            continue
        
        # 过滤条件2: 形状过滤
        # 原理: 细胞通常接近圆形，长宽比不会太大
        # 阈值说明:
        #   - 3.0: 最大长宽比 (排除细长的异常区域)
        if aspect_ratio > 3.0:
            print(f"  {i:<5} {area:<10} {aspect_ratio:<10.2f} {circularity:<10.2f} 形状不符 (长宽比>3.0)")
            continue
        
        # 通过所有过滤条件，认为是有效细胞
        print(f"  {i:<5} {area:<10} {aspect_ratio:<10.2f} {circularity:<10.2f} ✓ 有效")
        
        cells.append({
            'id': i,
            'area': area,
            'centroid': centroids[i],
            'circularity': circularity,
            'aspect_ratio': aspect_ratio,
            'width': w,
            'height': h
        })
    
    # ========== 步骤7: 结果统计 ==========
    print("\n" + "="*60)
    print("统计结果")
    print("="*60)
    print(f"检测到的有效细胞数量: {len(cells)}")
    
    if len(cells) > 0:
        areas = [cell['area'] for cell in cells]
        print(f"平均细胞面积: {np.mean(areas):.2f} 像素")
        print(f"最小细胞面积: {np.min(areas)} 像素")
        print(f"最大细胞面积: {np.max(areas)} 像素")
        
        circularities = [cell['circularity'] for cell in cells]
        print(f"平均圆度: {np.mean(circularities):.3f}")
    
    # ========== 可视化处理步骤 ==========
    if show_steps:
        visualize_results(microscope_image, gray, blurred, binary, 
                         labels, num_labels, cells, stats, centroids)
    
    return len(cells), cells


def visualize_results(original, gray, blurred, binary, labels, 
                      num_labels, cells, stats, centroids):
    """
    可视化处理步骤和结果
    
    参数:
        original: 原始图像
        gray: 灰度图
        blurred: 模糊后的图像
        binary: 二值图
        labels: 标签图
        num_labels: 连通域数量
        cells: 有效细胞列表
        stats: 统计信息
        centroids: 质心坐标
    """
    fig = plt.figure(figsize=(18, 12))
    
    # 显示处理步骤
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title('1. 原始显微图像')
    plt.axis('off')
    
    plt.subplot(2, 4, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('2. 灰度图')
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(blurred, cmap='gray')
    plt.title('3. 高斯模糊')
    plt.axis('off')
    
    plt.subplot(2, 4, 4)
    plt.imshow(binary, cmap='gray')
    plt.title('4. 二值化')
    plt.axis('off')
    
    # 显示所有连通域（彩色）
    plt.subplot(2, 4, 5)
    np.random.seed(42)
    colors = np.random.randint(0, 255, (num_labels, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # 背景设为黑色
    colored_labels = colors[labels]
    plt.imshow(colored_labels)
    plt.title(f'5. 所有连通域 ({num_labels-1}个)')
    plt.axis('off')
    
    # 显示过滤后的结果
    plt.subplot(2, 4, 6)
    filtered = np.zeros_like(binary)
    for cell in cells:
        filtered[labels == cell['id']] = 255
    plt.imshow(filtered, cmap='gray')
    plt.title(f'6. 过滤后 ({len(cells)}个细胞)')
    plt.axis('off')
    
    # 显示标注结果
    plt.subplot(2, 4, 7)
    result = cv2.cvtColor(original.copy(), cv2.COLOR_BGR2RGB)
    for cell in cells:
        i = cell['id']
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[i]
        
        # 绘制边界框
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
        # 绘制质心
        cv2.circle(result, (int(cx), int(cy)), 3, (255, 0, 0), -1)
        # 添加编号
        cv2.putText(result, f"#{i}", (x, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    plt.imshow(result)
    plt.title('7. 标注结果\n(绿框=边界, 红点=质心)')
    plt.axis('off')
    
    # 显示统计信息
    plt.subplot(2, 4, 8)
    plt.axis('off')
    stats_text = f"统计信息\n\n"
    stats_text += f"检测到的细胞: {len(cells)}个\n\n"
    if len(cells) > 0:
        areas = [cell['area'] for cell in cells]
        stats_text += f"平均面积: {np.mean(areas):.0f}像素\n"
        stats_text += f"面积范围: {np.min(areas)}-{np.max(areas)}\n\n"
        circularities = [cell['circularity'] for cell in cells]
        stats_text += f"平均圆度: {np.mean(circularities):.3f}\n"
    plt.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center')
    
    plt.tight_layout()
    plt.savefig('cell_counting_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'cell_counting_result.png'")


def main():
    """
    主函数：运行细胞计数演示
    """
    print("\n" + "="*60)
    print("细胞计数与分析 - 连通域分析应用")
    print("="*60)
    print("\n本示例演示如何使用连通域分析进行细胞计数")
    print("包含完整的数据流和原理说明\n")
    
    # 创建合成的细胞图像
    print("创建合成细胞图像...")
    cell_image = create_synthetic_cell_image()
    
    # 执行细胞计数
    cell_count, cells_info = count_cells(cell_image, show_steps=True)
    
    print("\n" + "="*60)
    print("演示完成！")
    print("="*60)
    print(f"\n最终结果: 检测到 {cell_count} 个细胞")
    print("\n关键技术点:")
    print("  1. 自适应阈值处理光照不均")
    print("  2. 形态学操作去噪和填充")
    print("  3. 连通域分析识别独立细胞")
    print("  4. 多特征过滤提高准确性")


if __name__ == "__main__":
    main()
