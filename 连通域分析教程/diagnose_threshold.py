#!/usr/bin/env python3
"""
自适应阈值诊断工具
帮助理解不同参数对二值化结果的影响
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import platform

# 配置中文字体
system = platform.system()
if system == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'STHeiti']
elif system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Droid Sans Fallback', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def create_test_image():
    """创建测试图像"""
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    cells_positions = [
        (100, 100, 25), (200, 120, 30), (320, 100, 28), (450, 130, 26),
        (150, 250, 32), (300, 270, 29), (480, 250, 27),
        (100, 350, 31), (250, 360, 25), (420, 340, 30),
    ]
    
    for x, y, r in cells_positions:
        cv2.circle(img, (x, y), r, (120, 120, 120), -1)
        cv2.circle(img, (x, y), r//2, (80, 80, 80), -1)
    
    for _ in range(20):
        x = np.random.randint(0, 600)
        y = np.random.randint(0, 400)
        cv2.circle(img, (x, y), 2, (150, 150, 150), -1)
    
    noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
    img = cv2.add(img, noise)
    
    return img


def test_threshold_params(img, block_sizes, c_values):
    """测试不同的阈值参数组合"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    n_blocks = len(block_sizes)
    n_cs = len(c_values)
    
    fig = plt.figure(figsize=(4 * n_cs, 4 * n_blocks))
    
    for i, block_size in enumerate(block_sizes):
        for j, c in enumerate(c_values):
            binary = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, block_size, c
            )
            
            # 计算统计信息
            foreground = np.sum(binary == 255)
            total = binary.size
            fg_percent = foreground / total * 100
            
            # 连通域分析
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
            
            # 过滤小噪声
            valid_components = 0
            for k in range(1, num_labels):
                area = stats[k, cv2.CC_STAT_AREA]
                if area > 50:
                    valid_components += 1
            
            # 显示结果
            ax = plt.subplot(n_blocks, n_cs, i * n_cs + j + 1)
            ax.imshow(binary, cmap='gray')
            ax.set_title(f'blockSize={block_size}, C={c}\n'
                        f'前景:{fg_percent:.1f}% | 连通域:{num_labels-1} | 有效:{valid_components}',
                        fontsize=9)
            ax.axis('off')
            
            # 添加评估
            if fg_percent < 1:
                ax.text(0.5, 0.95, '⚠️ 全黑', transform=ax.transAxes,
                       ha='center', va='top', color='red', fontsize=12,
                       bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
            elif fg_percent > 90:
                ax.text(0.5, 0.95, '⚠️ 全白', transform=ax.transAxes,
                       ha='center', va='top', color='red', fontsize=12,
                       bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
            elif 5 <= fg_percent <= 30 and valid_components >= 8:
                ax.text(0.5, 0.95, '✓ 良好', transform=ax.transAxes,
                       ha='center', va='top', color='green', fontsize=12,
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig('threshold_diagnosis.png', dpi=150, bbox_inches='tight')
    print("\n诊断结果已保存为 'threshold_diagnosis.png'")
    plt.show()


def analyze_image(img):
    """分析图像特征"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    print("=" * 70)
    print("图像特征分析")
    print("=" * 70)
    
    # 统计信息
    mean_val = np.mean(gray)
    std_val = np.std(gray)
    min_val = np.min(gray)
    max_val = np.max(gray)
    
    print(f"\n灰度值统计:")
    print(f"  - 平均值: {mean_val:.1f}")
    print(f"  - 标准差: {std_val:.1f}")
    print(f"  - 最小值: {min_val}")
    print(f"  - 最大值: {max_val}")
    
    # 判断图像类型
    print(f"\n图像类型判断:")
    if mean_val > 200:
        print(f"  ✓ 白色背景 + 深色细胞")
        print(f"  → 使用 THRESH_BINARY_INV")
        print(f"  → C值范围: 1-5 (较小)")
    elif mean_val < 100:
        print(f"  ✓ 深色背景 + 亮色细胞")
        print(f"  → 使用 THRESH_BINARY")
        print(f"  → C值范围: 5-15 (较大)")
    else:
        print(f"  ⚠️ 中等亮度，需要进一步分析")
    
    # 对比度分析
    print(f"\n对比度分析:")
    if std_val > 50:
        print(f"  ✓ 对比度良好 (标准差={std_val:.1f})")
    elif std_val > 30:
        print(f"  ⚠️ 对比度中等 (标准差={std_val:.1f})")
    else:
        print(f"  ✗ 对比度较低 (标准差={std_val:.1f})")
        print(f"  → 建议使用CLAHE增强对比度")
    
    print("\n" + "=" * 70)


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("自适应阈值诊断工具")
    print("=" * 70)
    print("\n本工具将测试不同的参数组合，帮助您找到最佳参数\n")
    
    # 创建测试图像
    print("创建测试图像...")
    img = create_test_image()
    
    # 分析图像特征
    analyze_image(img)
    
    # 测试参数组合
    print("\n开始测试参数组合...")
    print("这将生成一个对比图，显示不同参数的效果\n")
    
    # 定义测试参数
    block_sizes = [11, 21, 31]  # 邻域大小
    c_values = [1, 2, 5, 10]    # C值
    
    print(f"测试配置:")
    print(f"  - blockSize: {block_sizes}")
    print(f"  - C值: {c_values}")
    print(f"  - 总共: {len(block_sizes) * len(c_values)} 种组合\n")
    
    # 执行测试
    test_threshold_params(img, block_sizes, c_values)
    
    print("\n" + "=" * 70)
    print("诊断完成！")
    print("=" * 70)
    print("\n查看 'threshold_diagnosis.png' 找到最佳参数组合")
    print("\n评估标准:")
    print("  ✓ 良好: 前景占比5-30%，有效连通域≥8")
    print("  ⚠️ 全黑: 前景占比<1%，C值过大")
    print("  ⚠️ 全白: 前景占比>90%，C值过小")
    print("\n推荐:")
    print("  - 对于本demo（白背景+深色细胞）: blockSize=11, C=2")
    print("  - 如果细胞较大: 增大blockSize到21或31")
    print("  - 如果二值化后全黑: 减小C值到1")
    print("  - 如果二值化后只有小白点: 保持C值小(1-2)，增大blockSize")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
