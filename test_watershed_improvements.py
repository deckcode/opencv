#!/usr/bin/env python3
"""
测试改进后的分水岭算法案例
"""

import numpy as np
import matplotlib.pyplot as plt

def test_coin_layout():
    """测试硬币布局"""
    print("测试紧密贴合的硬币布局...")
    
    # 创建图像
    img = np.zeros((500, 700), dtype=np.uint8)
    
    # 新的硬币位置（紧密贴合）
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
    
    # 绘制硬币（使用matplotlib的circle）
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 700)
    ax.set_ylim(0, 500)
    ax.set_aspect('equal')
    
    # 绘制每个硬币
    for i, (x, y, r) in enumerate(coins):
        circle = plt.Circle((x, y), r, fill=True, color='lightgray', 
                          edgecolor='black', linewidth=2, alpha=0.8)
        ax.add_patch(circle)
        ax.text(x, y, str(i+1), ha='center', va='center', fontsize=8, fontweight='bold')
    
    ax.set_title(f'Tightly Packed Coins Layout\n({len(coins)} coins with overlapping)', fontsize=14)
    ax.invert_yaxis()  # 翻转Y轴以匹配图像坐标
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('coin_layout_test.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 分析重叠情况
    overlaps = 0
    for i, (x1, y1, r1) in enumerate(coins):
        for j, (x2, y2, r2) in enumerate(coins[i+1:], i+1):
            distance = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            if distance < (r1 + r2):
                overlaps += 1
                print(f"  硬币 {i+1} 和 {j+1} 重叠，距离={distance:.1f}, 半径和={r1+r2}")
    
    print(f"\n总计 {overlaps} 对硬币重叠")
    print(f"重叠率: {overlaps/(len(coins)*(len(coins)-1)/2)*100:.1f}%")


def test_cell_layout():
    """测试细胞布局"""
    print("\n测试紧密贴合的细胞布局...")
    
    # 新的细胞位置（紧密贴合）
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
    
    # 绘制细胞布局
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 400)
    ax.set_aspect('equal')
    
    # 绘制每个细胞（椭圆）
    from matplotlib.patches import Ellipse
    
    for i, (center, axes, angle) in enumerate(cells):
        ellipse = Ellipse(center, axes[0]*2, axes[1]*2, angle=angle,
                         fill=True, color='lightblue', edgecolor='darkblue', 
                         linewidth=1.5, alpha=0.7)
        ax.add_patch(ellipse)
        ax.text(center[0], center[1], str(i+1), ha='center', va='center', 
               fontsize=7, fontweight='bold')
    
    ax.set_title(f'Tightly Packed Cells Layout\n({len(cells)} cells with overlapping)', fontsize=14)
    ax.invert_yaxis()  # 翻转Y轴以匹配图像坐标
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cell_layout_test.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 分析重叠情况（简化计算）
    overlaps = 0
    for i, (center1, axes1, _) in enumerate(cells):
        for j, (center2, axes2, _) in enumerate(cells[i+1:], i+1):
            distance = np.sqrt((center2[0]-center1[0])**2 + (center2[1]-center1[1])**2)
            avg_radius = (max(axes1) + max(axes2)) / 2
            if distance < avg_radius:
                overlaps += 1
    
    print(f"\n总计约 {overlaps} 对细胞重叠")
    print(f"重叠率: {overlaps/(len(cells)*(len(cells)-1)/2)*100:.1f}%")


def main():
    print("="*60)
    print("分水岭算法改进测试")
    print("Watershed Algorithm Improvement Test")
    print("="*60)
    
    test_coin_layout()
    test_cell_layout()
    
    print("\n" + "="*60)
    print("测试完成！")
    print("改进要点：")
    print("1. 硬币间距从90-130像素缩小到85-90像素")
    print("2. 细胞重叠度显著增加")
    print("3. 形成更具挑战性的分割场景")
    print("4. 更好地展示分水岭算法的分离能力")
    print("="*60)


if __name__ == "__main__":
    main()