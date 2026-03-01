"""
图像细化高级应用Demo
====================

展示图像细化在实际场景中的高级应用：
1. 手写数字识别预处理
2. 血管网络分析
3. 电路板走线提取
4. 细化质量评估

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
    """Zhang-Suen细化算法"""
    img = img.copy()
    img[img > 0] = 1
    
    def neighbors(x, y):
        return [img[x-1,y], img[x-1,y+1], img[x,y+1], img[x+1,y+1],
                img[x+1,y], img[x+1,y-1], img[x,y-1], img[x-1,y-1]]
    
    def transitions(neighbors):
        n = neighbors + neighbors[0:1]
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


def handwritten_digit_recognition():
    """
    应用1: 手写数字识别预处理
    展示细化在MNIST风格数字识别中的应用
    """
    print("\n" + "="*70)
    print("应用1: 手写数字识别预处理")
    print("="*70)
    
    # 创建手写数字图像（模拟粗笔画）
    digits = []
    for digit in ['0', '1', '2', '3']:
        img = np.zeros((100, 100), dtype=np.uint8)
        cv2.putText(img, digit, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 12)
        digits.append(img)
    
    print("\n步骤1: 准备手写数字图像")
    print(f"  - 数字数量: {len(digits)}")
    
    print("\n步骤2: 应用细化算法")
    thinned_digits = []
    for i, digit in enumerate(digits):
        thinned, iterations = zhang_suen_thinning(digit)
        thinned_digits.append(thinned)
        print(f"  - 数字{i}: {iterations}次迭代")
    
    print("\n步骤3: 提取特征")
    # 计算特征：端点数、分叉点数、周长等
    features = []
    for thinned in thinned_digits:
        endpoints = 0
        bifurcations = 0
        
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
                    
                    if count == 1:
                        endpoints += 1
                    elif count >= 3:
                        bifurcations += 1
        
        perimeter = np.sum(thinned == 255)
        features.append({
            'endpoints': endpoints,
            'bifurcations': bifurcations,
            'perimeter': perimeter
        })
    
    print("\n特征统计:")
    for i, feat in enumerate(features):
        print(f"  数字{i}: 端点={feat['endpoints']}, "
              f"分叉={feat['bifurcations']}, 周长={feat['perimeter']}")
    
    # 可视化
    fig = plt.figure(figsize=(16, 8))
    
    for i in range(4):
        # 原始图像
        plt.subplot(2, 4, i+1)
        plt.imshow(digits[i], cmap='gray')
        plt.title(f'原始数字 {i}')
        plt.axis('off')
        
        # 细化结果
        plt.subplot(2, 4, i+5)
        plt.imshow(thinned_digits[i], cmap='gray')
        feat = features[i]
        plt.title(f'细化结果\n端点:{feat["endpoints"]} 分叉:{feat["bifurcations"]}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('handwritten_digit_thinning.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'handwritten_digit_thinning.png'")


def vessel_network_analysis():
    """
    应用2: 血管网络分析
    模拟医学图像中的血管骨架提取和分析
    """
    print("\n" + "="*70)
    print("应用2: 血管网络分析")
    print("="*70)
    
    # 创建模拟血管网络
    img = np.zeros((400, 400), dtype=np.uint8)
    
    # 主血管
    cv2.line(img, (50, 200), (350, 200), 255, 15)
    
    # 分支血管
    cv2.line(img, (150, 200), (100, 100), 255, 10)
    cv2.line(img, (150, 200), (100, 300), 255, 10)
    cv2.line(img, (250, 200), (300, 100), 255, 10)
    cv2.line(img, (250, 200), (300, 300), 255, 10)
    
    # 细小分支
    cv2.line(img, (100, 100), (50, 50), 255, 6)
    cv2.line(img, (300, 100), (350, 50), 255, 6)
    
    print("\n步骤1: 创建血管网络图像")
    print(f"  - 图像大小: {img.shape}")
    
    print("\n步骤2: 提取血管骨架")
    thinned, iterations = zhang_suen_thinning(img)
    print(f"  - 迭代次数: {iterations}")
    
    print("\n步骤3: 分析血管网络")
    # 查找分叉点和端点
    bifurcations = []
    endpoints = []
    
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
                
                if count == 1:
                    endpoints.append((j, i))
                elif count >= 3:
                    bifurcations.append((j, i))
    
    print(f"  - 分叉点: {len(bifurcations)}个")
    print(f"  - 端点: {len(endpoints)}个")
    
    # 计算血管总长度
    vessel_length = np.sum(thinned == 255)
    print(f"  - 血管总长度: {vessel_length}像素")
    
    # 可视化
    fig = plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始血管图像')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(thinned, cmap='gray')
    plt.title(f'血管骨架\n长度: {vessel_length}像素')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    # 标记特征点
    result = cv2.cvtColor(thinned, cv2.COLOR_GRAY2BGR)
    for x, y in bifurcations:
        cv2.circle(result, (x, y), 4, (0, 0, 255), -1)  # 红色分叉点
    for x, y in endpoints:
        cv2.circle(result, (x, y), 4, (0, 255, 0), -1)  # 绿色端点
    
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f'特征点标记\n红:分叉({len(bifurcations)}) 绿:端点({len(endpoints)})')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('vessel_network_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'vessel_network_analysis.png'")


def pcb_trace_extraction():
    """
    应用3: 电路板走线提取
    提取PCB走线的中心线用于电路分析
    """
    print("\n" + "="*70)
    print("应用3: 电路板走线提取")
    print("="*70)
    
    # 创建模拟PCB走线
    img = np.zeros((300, 400), dtype=np.uint8)
    
    # 绘制走线（不同宽度）
    cv2.line(img, (50, 50), (350, 50), 255, 20)    # 粗走线
    cv2.line(img, (50, 150), (350, 150), 255, 12)  # 中等走线
    cv2.line(img, (50, 250), (350, 250), 255, 8)   # 细走线
    
    # 添加焊盘
    cv2.circle(img, (50, 50), 25, 255, -1)
    cv2.circle(img, (350, 50), 25, 255, -1)
    cv2.circle(img, (50, 150), 20, 255, -1)
    cv2.circle(img, (350, 150), 20, 255, -1)
    
    print("\n步骤1: 创建PCB走线图像")
    print(f"  - 图像大小: {img.shape}")
    
    print("\n步骤2: 提取走线中心线")
    thinned, iterations = zhang_suen_thinning(img)
    print(f"  - 迭代次数: {iterations}")
    
    print("\n步骤3: 测量走线长度")
    # 使用连通域分析分离不同走线
    num_labels, labels = cv2.connectedComponents(thinned)
    
    trace_lengths = []
    for label in range(1, num_labels):
        length = np.sum(labels == label)
        trace_lengths.append(length)
    
    print(f"  - 检测到{len(trace_lengths)}条走线")
    for i, length in enumerate(trace_lengths):
        print(f"    走线{i+1}: {length}像素")
    
    # 可视化
    fig = plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始PCB走线')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(thinned, cmap='gray')
    plt.title(f'走线中心线\n({iterations}次迭代)')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    # 为不同走线分配颜色
    colored = np.zeros((*img.shape, 3), dtype=np.uint8)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for label in range(1, min(num_labels, len(colors)+1)):
        colored[labels == label] = colors[label-1]
    
    plt.imshow(colored)
    plt.title(f'走线分类\n共{len(trace_lengths)}条')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('pcb_trace_extraction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'pcb_trace_extraction.png'")


def thinning_quality_evaluation():
    """
    应用4: 细化质量评估
    对比不同预处理方法对细化结果的影响
    """
    print("\n" + "="*70)
    print("应用4: 细化质量评估")
    print("="*70)
    
    # 创建带噪声的测试图像
    img = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(img, (100, 100), 60, 255, -1)
    
    # 添加噪声
    noise = np.random.randint(0, 50, img.shape, dtype=np.uint8)
    img_noisy = cv2.add(img, noise)
    _, img_noisy = cv2.threshold(img_noisy, 127, 255, cv2.THRESH_BINARY)
    
    print("\n测试不同预处理方法:")
    
    # 方法1: 直接细化（有噪声）
    print("\n  方法1: 直接细化")
    thin1, iter1 = zhang_suen_thinning(img_noisy)
    print(f"    - 迭代次数: {iter1}")
    
    # 方法2: 形态学开运算 + 细化
    print("\n  方法2: 开运算 + 细化")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    img_opened = cv2.morphologyEx(img_noisy, cv2.MORPH_OPEN, kernel)
    thin2, iter2 = zhang_suen_thinning(img_opened)
    print(f"    - 迭代次数: {iter2}")
    
    # 方法3: 高斯模糊 + 二值化 + 细化
    print("\n  方法3: 高斯模糊 + 细化")
    img_blurred = cv2.GaussianBlur(img_noisy, (5, 5), 0)
    _, img_blurred = cv2.threshold(img_blurred, 127, 255, cv2.THRESH_BINARY)
    thin3, iter3 = zhang_suen_thinning(img_blurred)
    print(f"    - 迭代次数: {iter3}")
    
    # 方法4: 理想情况（无噪声）
    print("\n  方法4: 理想情况（无噪声）")
    thin4, iter4 = zhang_suen_thinning(img)
    print(f"    - 迭代次数: {iter4}")
    
    # 评估指标
    def evaluate_skeleton(skeleton):
        """评估骨架质量"""
        # 计算毛刺数（端点数）
        endpoints = 0
        rows, cols = skeleton.shape
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                if skeleton[i,j] == 255:
                    neighbors = [
                        skeleton[i-1,j-1], skeleton[i-1,j], skeleton[i-1,j+1],
                        skeleton[i,j-1], skeleton[i,j+1],
                        skeleton[i+1,j-1], skeleton[i+1,j], skeleton[i+1,j+1]
                    ]
                    if sum(n == 255 for n in neighbors) == 1:
                        endpoints += 1
        
        # 计算骨架长度
        length = np.sum(skeleton == 255)
        
        return endpoints, length
    
    print("\n质量评估:")
    for i, (thin, method) in enumerate([
        (thin1, "直接细化"),
        (thin2, "开运算+细化"),
        (thin3, "高斯模糊+细化"),
        (thin4, "理想情况")
    ], 1):
        endpoints, length = evaluate_skeleton(thin)
        print(f"  {method}:")
        print(f"    - 端点数: {endpoints} (越少越好)")
        print(f"    - 骨架长度: {length}")
    
    # 可视化
    fig = plt.figure(figsize=(16, 8))
    
    plt.subplot(2, 4, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像\n(无噪声)')
    plt.axis('off')
    
    plt.subplot(2, 4, 2)
    plt.imshow(img_noisy, cmap='gray')
    plt.title('噪声图像')
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(img_opened, cmap='gray')
    plt.title('开运算处理')
    plt.axis('off')
    
    plt.subplot(2, 4, 4)
    plt.imshow(img_blurred, cmap='gray')
    plt.title('高斯模糊处理')
    plt.axis('off')
    
    plt.subplot(2, 4, 5)
    plt.imshow(thin4, cmap='gray')
    ep4, len4 = evaluate_skeleton(thin4)
    plt.title(f'理想细化\n端点:{ep4} 长度:{len4}')
    plt.axis('off')
    
    plt.subplot(2, 4, 6)
    plt.imshow(thin1, cmap='gray')
    ep1, len1 = evaluate_skeleton(thin1)
    plt.title(f'直接细化\n端点:{ep1} 长度:{len1}')
    plt.axis('off')
    
    plt.subplot(2, 4, 7)
    plt.imshow(thin2, cmap='gray')
    ep2, len2 = evaluate_skeleton(thin2)
    plt.title(f'开运算+细化\n端点:{ep2} 长度:{len2}')
    plt.axis('off')
    
    plt.subplot(2, 4, 8)
    plt.imshow(thin3, cmap='gray')
    ep3, len3 = evaluate_skeleton(thin3)
    plt.title(f'高斯+细化\n端点:{ep3} 长度:{len3}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('thinning_quality_evaluation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'thinning_quality_evaluation.png'")


def main():
    """主函数"""
    print("=" * 70)
    print("图像细化高级应用Demo")
    print("=" * 70)
    
    # 1. 手写数字识别
    handwritten_digit_recognition()
    
    # 2. 血管网络分析
    vessel_network_analysis()
    
    # 3. PCB走线提取
    pcb_trace_extraction()
    
    # 4. 细化质量评估
    thinning_quality_evaluation()
    
    print("\n" + "=" * 70)
    print("高级应用Demo运行完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
