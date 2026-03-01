#!/usr/bin/env python3
"""
测试修复后的交互式填充功能
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def test_flood_fill_interactive():
    """测试交互式漫水填充"""
    print("测试交互式漫水填充...")
    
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
    
    print("创建了4个封闭区域")
    
    # 模拟点击填充
    click_points = [
        ((150, 200), (255, 100, 100)),  # 圆形中心 - 红色
        ((400, 200), (100, 255, 100)),  # 矩形中心 - 绿色
        ((300, 85), (100, 100, 255)),   # 上三角中心 - 蓝色
        ((300, 350), (255, 255, 100)),  # 下三角中心 - 黄色
    ]
    
    img_result = img.copy()
    
    print("\n执行填充:")
    for i, (point, color) in enumerate(click_points, 1):
        h, w = img_result.shape[:2]
        mask = np.zeros((h+2, w+2), dtype=np.uint8)
        
        # 使用小容差，只填充相似颜色的区域
        flags = 4 | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
        area, _, _, rect = cv2.floodFill(
            img_result, mask, point, color, 
            (15, 15, 15), (15, 15, 15), flags
        )
        print(f"  点击{i}: 位置{point}, 颜色{color}, 填充面积={area}像素")
    
    # 保存结果
    fig = plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    for i, (point, _) in enumerate(click_points, 1):
        plt.plot(point[0], point[1], 'r*', markersize=15)
        plt.text(point[0]+10, point[1], f'{i}', color='red', fontsize=12, fontweight='bold')
    plt.title('Before Fill (Click Points)')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
    plt.title('After Fill (Colored Regions)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('test_flood_fill_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n测试完成！结果保存为 'test_flood_fill_result.png'")
    
    # 验证填充是否成功
    success_count = 0
    for i, (point, color) in enumerate(click_points, 1):
        pixel_color = img_result[point[1], point[0]]  # 注意：y, x顺序
        if not np.array_equal(pixel_color, [220, 220, 220]) and not np.array_equal(pixel_color, [255, 255, 255]):
            success_count += 1
            print(f"  ✓ 区域{i}填充成功: {pixel_color}")
        else:
            print(f"  ✗ 区域{i}填充失败: {pixel_color}")
    
    print(f"\n总结: {success_count}/{len(click_points)} 个区域填充成功")
    return success_count == len(click_points)

if __name__ == "__main__":
    success = test_flood_fill_interactive()
    if success:
        print("✓ 所有测试通过！")
    else:
        print("✗ 部分测试失败")