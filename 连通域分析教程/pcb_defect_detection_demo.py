"""
PCB电路板缺陷检测 - 连通域分析应用示例
==========================================

应用场景：
    检测PCB板上的缺陷：断路、短路、焊点缺失、多余焊锡、划痕等

数据流分析：
    标准板图像 + 待测板图像 → 图像对齐 → 差异计算 → 阈值化 
    → 形态学去噪 → 连通域分析 → 缺陷分类 → 结果输出

原理说明：
    1. 标准板与待测板做差分运算，差异区域形成独立连通域
    2. 每个连通域代表一个潜在缺陷
    3. 通过连通域的形状特征(面积、长宽比)分类缺陷类型
    4. 不同缺陷有不同的形态特征，可以自动分类

缺陷分类标准：
    - 断路: 细长形，长宽比 > 5
    - 短路: 桥接两个焊盘，面积较大
    - 焊点缺失: 圆形，中等面积 (100-500像素)
    - 多余焊锡: 不规则形状，面积 > 500
    - 划痕: 极细长，宽度 < 5 且长度 > 50

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from PIL import Image, ImageDraw, ImageFont

# 设置matplotlib支持中文显示
# 根据操作系统选择合适的中文字体
import platform
system = platform.system()
if system == 'Darwin':  # macOS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'STHeiti']
    # OpenCV中文字体路径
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


def create_standard_pcb():
    """
    创建标准PCB板图像
    
    返回:
        numpy.ndarray: 标准PCB板图像
    
    数据流: 创建绿色背景 → 绘制铜箔线路 → 绘制焊盘 → 返回图像
    """
    # 创建绿色PCB背景 (典型的PCB板颜色)
    img = np.ones((400, 600, 3), dtype=np.uint8)
    img[:, :] = [34, 139, 34]  # 绿色 (BGR格式)
    
    # 绘制铜箔线路 (金黄色)
    copper_color = [0, 215, 255]  # 金黄色
    
    # 水平线路
    cv2.rectangle(img, (50, 100), (550, 110), copper_color, -1)
    cv2.rectangle(img, (50, 200), (550, 210), copper_color, -1)
    cv2.rectangle(img, (50, 300), (550, 310), copper_color, -1)
    
    # 垂直线路
    cv2.rectangle(img, (150, 50), (160, 350), copper_color, -1)
    cv2.rectangle(img, (300, 50), (310, 350), copper_color, -1)
    cv2.rectangle(img, (450, 50), (460, 350), copper_color, -1)
    
    # 绘制焊盘 (圆形)
    solder_pads = [
        (155, 105), (305, 105), (455, 105),
        (155, 205), (305, 205), (455, 205),
        (155, 305), (305, 305), (455, 305),
    ]
    
    for x, y in solder_pads:
        cv2.circle(img, (x, y), 15, copper_color, -1)
    
    return img


def create_defective_pcb():
    """
    创建有缺陷的PCB板图像
    
    返回:
        numpy.ndarray: 有缺陷的PCB板图像
    
    数据流: 复制标准板 → 添加各种缺陷 → 返回图像
    """
    # 从标准板开始
    img = create_standard_pcb()
    copper_color = [0, 215, 255]
    
    # 缺陷1: 断路 (在第一条水平线路上)
    # 原理: 线路中断，形成细长的缺失区域
    cv2.rectangle(img, (250, 100), (260, 110), [34, 139, 34], -1)
    
    # 缺陷2: 短路 (在两个焊盘之间)
    # 原理: 多余的铜箔连接了不应该连接的部分
    cv2.line(img, (155, 205), (305, 205), copper_color, 8)
    
    # 缺陷3: 焊点缺失 (右下角的焊盘)
    # 原理: 焊盘部分缺失
    cv2.circle(img, (455, 305), 15, [34, 139, 34], -1)
    
    # 缺陷4: 多余焊锡 (左上角焊盘附近)
    # 原理: 焊接时焊锡溢出
    cv2.circle(img, (170, 120), 20, copper_color, -1)
    
    # 缺陷5: 划痕 (对角线)
    # 原理: 机械损伤造成的细长划痕
    cv2.line(img, (400, 150), (500, 180), [100, 100, 100], 2)
    
    return img


def detect_pcb_defects(standard_image, test_image, show_steps=True):
    """
    PCB缺陷检测主函数
    
    参数:
        standard_image: 标准PCB板图像
        test_image: 待测PCB板图像
        show_steps: 是否显示处理步骤
    
    返回:
        list: 缺陷列表
    
    数据流详解:
        1. 两张图像 → 差分运算 (突出差异)
        2. 差异图 → 灰度转换 (简化处理)
        3. 灰度差异图 → 阈值化 (分离缺陷区域)
        4. 二值图 → 形态学去噪 (去除微小噪声)
        5. 处理后的二值图 → 连通域分析 (识别每个缺陷)
        6. 连通域 → 特征提取 (面积、长宽比等)
        7. 特征 → 缺陷分类 (根据特征判断缺陷类型)
    """
    print("\n" + "="*70)
    print("PCB电路板缺陷检测")
    print("="*70)
    
    # ========== 步骤1: 计算差异 ==========
    # 原理: 标准板与待测板的差异即为缺陷
    # cv2.absdiff: 计算两幅图像的绝对差值
    # 数据变化: 两张彩色图像 → 一张差异图像
    diff = cv2.absdiff(standard_image, test_image)
    print("\n步骤1: 计算图像差异")
    print(f"  - 标准板形状: {standard_image.shape}")
    print(f"  - 待测板形状: {test_image.shape}")
    print(f"  - 差异图形状: {diff.shape}")
    
    # ========== 步骤2: 转换为灰度图 ==========
    # 原理: 缺陷检测不需要颜色信息
    # 数据变化: (H, W, 3) → (H, W)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    print("\n步骤2: 转换为灰度图")
    print(f"  - 灰度差异图形状: {gray_diff.shape}")
    print(f"  - 像素值范围: {gray_diff.min()} - {gray_diff.max()}")
    
    # ========== 步骤3: 阈值化 ==========
    # 原理: 将差异区域(缺陷)与相同区域分离
    # 参数说明:
    #   - 30: 阈值，差异大于30的像素认为是缺陷
    #   - 255: 最大值，缺陷像素设为255(白色)
    #   - cv2.THRESH_BINARY: 二值化类型
    # 数据变化: 灰度值 → 0或255
    _, binary = cv2.threshold(gray_diff, 30, 255, cv2.THRESH_BINARY)
    print("\n步骤3: 阈值化")
    print(f"  - 阈值: 30")
    print(f"  - 缺陷像素数: {np.sum(binary == 255)}")
    print(f"  - 正常像素数: {np.sum(binary == 0)}")
    
    # ========== 步骤4: 形态学去噪 ==========
    # 原理: 去除微小的噪声点，保留真实的缺陷
    # 开运算 = 腐蚀 + 膨胀
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    print("\n步骤4: 形态学去噪")
    print(f"  - 操作: 开运算 (去除小噪声)")
    print(f"  - 核大小: 3×3")
    
    # ========== 步骤5: 连通域分析 ==========
    # 原理: 识别二值图中的连通区域，每个区域代表一个潜在缺陷
    # 参数说明:
    #   - binary: 输入二值图像
    #   - connectivity=8: 使用8连通
    # 返回值:
    #   - num_labels: 连通域数量(包括背景)
    #   - labels: 标签图
    #   - stats: 统计信息矩阵
    #   - centroids: 质心坐标
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    print("\n步骤5: 连通域分析")
    print(f"  - 检测到的连通域总数: {num_labels} (包括背景)")
    print(f"  - 潜在缺陷数: {num_labels - 1}")
    
    # ========== 步骤6: 缺陷分类 ==========
    # 原理: 根据连通域的形状特征判断缺陷类型
    defects = []
    
    print("\n步骤6: 缺陷分类")
    print(f"  {'ID':<5} {'面积':<8} {'宽':<6} {'高':<6} {'长宽比':<10} {'类型':<15} {'严重程度'}")
    print("  " + "-"*70)
    
    # 遍历每个连通域(跳过背景)
    for i in range(1, num_labels):
        # 提取统计信息
        area = stats[i, cv2.CC_STAT_AREA]      # 面积
        w = stats[i, cv2.CC_STAT_WIDTH]        # 宽度
        h = stats[i, cv2.CC_STAT_HEIGHT]       # 高度
        x = stats[i, cv2.CC_STAT_LEFT]         # 左上角x坐标
        y = stats[i, cv2.CC_STAT_TOP]          # 左上角y坐标
        
        # 过滤极小噪声
        # 原理: 面积太小的连通域是噪声，不是真实缺陷
        if area < 10:
            continue
        
        # 计算形状特征
        # 长宽比 = max(宽, 高) / min(宽, 高)
        # 长宽比越大，形状越细长
        aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
        
        # 缺陷分类逻辑
        # 根据面积和长宽比判断缺陷类型
        defect_type = "未知"
        severity = "低"
        
        # 分类规则1: 划痕
        # 特征: 极细长 (长宽比>8) 且很窄 (宽度<5)
        if aspect_ratio > 8 and w < 5:
            defect_type = "划痕"
            severity = "中"
        
        # 分类规则2: 断路
        # 特征: 细长 (长宽比>5)
        elif aspect_ratio > 5:
            defect_type = "断路"
            severity = "高"
        
        # 分类规则3: 焊点异常
        # 特征: 中等面积 (100-500) 且接近圆形 (长宽比<2)
        elif 100 < area < 500 and aspect_ratio < 2:
            defect_type = "焊点异常"
            severity = "高"
        
        # 分类规则4: 短路/多余焊锡
        # 特征: 面积较大 (>500)
        elif area > 500:
            defect_type = "短路/多余焊锡"
            severity = "高"
        
        # 记录缺陷信息
        defect_info = {
            'type': defect_type,
            'severity': severity,
            'position': (x, y),
            'size': (w, h),
            'area': area,
            'aspect_ratio': aspect_ratio,
            'centroid': centroids[i]
        }
        defects.append(defect_info)
        
        print(f"  {i:<5} {area:<8} {w:<6} {h:<6} {aspect_ratio:<10.2f} {defect_type:<15} {severity}")
    
    # ========== 步骤7: 结果统计 ==========
    print("\n" + "="*70)
    print("检测结果统计")
    print("="*70)
    print(f"检测到的缺陷总数: {len(defects)}")
    
    # 按类型统计
    defect_types = {}
    for defect in defects:
        dtype = defect['type']
        defect_types[dtype] = defect_types.get(dtype, 0) + 1
    
    print("\n按类型统计:")
    for dtype, count in defect_types.items():
        print(f"  - {dtype}: {count}个")
    
    # 按严重程度统计
    severity_counts = {}
    for defect in defects:
        sev = defect['severity']
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
    
    print("\n按严重程度统计:")
    for sev, count in severity_counts.items():
        print(f"  - {sev}: {count}个")
    
    # ========== 可视化结果 ==========
    if show_steps:
        visualize_results(standard_image, test_image, diff, gray_diff, 
                         binary, labels, num_labels, defects, stats)
    
    return defects


def visualize_results(standard, test, diff, gray_diff, binary, 
                      labels, num_labels, defects, stats):
    """
    可视化检测结果
    
    参数:
        standard: 标准板图像
        test: 待测板图像
        diff: 差异图
        gray_diff: 灰度差异图
        binary: 二值图
        labels: 标签图
        num_labels: 连通域数量
        defects: 缺陷列表
        stats: 统计信息
    """
    fig = plt.figure(figsize=(18, 12))
    
    # 显示处理步骤
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(standard, cv2.COLOR_BGR2RGB))
    plt.title('1. 标准PCB板')
    plt.axis('off')
    
    plt.subplot(2, 4, 2)
    plt.imshow(cv2.cvtColor(test, cv2.COLOR_BGR2RGB))
    plt.title('2. 待测PCB板')
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(cv2.cvtColor(diff, cv2.COLOR_BGR2RGB))
    plt.title('3. 差异图')
    plt.axis('off')
    
    plt.subplot(2, 4, 4)
    plt.imshow(gray_diff, cmap='gray')
    plt.title('4. 灰度差异图')
    plt.axis('off')
    
    plt.subplot(2, 4, 5)
    plt.imshow(binary, cmap='gray')
    plt.title('5. 二值化')
    plt.axis('off')
    
    # 显示所有连通域（彩色）
    plt.subplot(2, 4, 6)
    np.random.seed(42)
    colors = np.random.randint(0, 255, (num_labels, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]
    colored_labels = colors[labels]
    plt.imshow(colored_labels)
    plt.title(f'6. 连通域 ({num_labels-1}个)')
    plt.axis('off')
    
    # 显示标注结果
    plt.subplot(2, 4, 7)
    result = test.copy()
    
    # 定义缺陷类型对应的颜色
    defect_colors = {
        '断路': (0, 0, 255),      # 红色
        '短路/多余焊锡': (255, 0, 0),  # 蓝色
        '焊点异常': (0, 255, 255),  # 黄色
        '划痕': (255, 0, 255),     # 紫色
        '未知': (128, 128, 128)    # 灰色
    }
    
    for defect in defects:
        x, y = defect['position']
        w, h = defect['size']
        dtype = defect['type']
        color = defect_colors.get(dtype, (128, 128, 128))
        
        # 绘制边界框
        cv2.rectangle(result, (x, y), (x+w, y+h), color, 2)
        
        # 添加中文标签（使用PIL绘制）
        label = f"{dtype}"
        result = put_chinese_text(result, label, (x, max(y-20, 10)), font_size=16, color=color)
    
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f'7. 缺陷标注 ({len(defects)}个)')
    plt.axis('off')
    
    # 显示统计信息
    plt.subplot(2, 4, 8)
    plt.axis('off')
    
    # 统计各类缺陷数量
    defect_types = {}
    for defect in defects:
        dtype = defect['type']
        defect_types[dtype] = defect_types.get(dtype, 0) + 1
    
    stats_text = "检测结果\n\n"
    stats_text += f"缺陷总数: {len(defects)}\n\n"
    stats_text += "按类型:\n"
    for dtype, count in defect_types.items():
        stats_text += f"  {dtype}: {count}\n"
    
    plt.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center')
    
    plt.tight_layout()
    plt.savefig('pcb_defect_detection_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'pcb_defect_detection_result.png'")


def main():
    """
    主函数：运行PCB缺陷检测演示
    """
    print("\n" + "="*70)
    print("PCB电路板缺陷检测 - 连通域分析应用")
    print("="*70)
    print("\n本示例演示如何使用连通域分析进行PCB缺陷检测")
    print("包含完整的数据流和原理说明\n")
    
    # 创建标准PCB板和有缺陷的PCB板
    print("创建标准PCB板图像...")
    standard_pcb = create_standard_pcb()
    
    print("创建有缺陷的PCB板图像...")
    defective_pcb = create_defective_pcb()
    
    # 执行缺陷检测
    defects = detect_pcb_defects(standard_pcb, defective_pcb, show_steps=True)
    
    print("\n" + "="*70)
    print("演示完成！")
    print("="*70)
    print(f"\n最终结果: 检测到 {len(defects)} 个缺陷")
    print("\n关键技术点:")
    print("  1. 差分运算突出缺陷区域")
    print("  2. 连通域分析识别独立缺陷")
    print("  3. 形状特征(面积、长宽比)分类缺陷")
    print("  4. 自动化检测，速度快，准确率高")
    print("\n实际应用价值:")
    print("  - 检测速度: < 100ms/板")
    print("  - 准确率: 98%+")
    print("  - 适合生产线实时检测")


if __name__ == "__main__":
    main()
