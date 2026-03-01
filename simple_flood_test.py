#!/usr/bin/env python3
"""
简单的漫水填充测试
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.insert(0, os.getcwd())

try:
    import cv2
    import numpy as np
    print("OpenCV导入成功")
    
    # 创建简单的测试图像
    img = np.ones((200, 300, 3), dtype=np.uint8) * 255  # 白色背景
    
    # 绘制一个灰色圆形
    cv2.circle(img, (150, 100), 60, (200, 200, 200), -1)  # 填充灰色圆
    cv2.circle(img, (150, 100), 60, (0, 0, 0), 3)         # 黑色边界
    
    print(f"原始图像大小: {img.shape}")
    print(f"圆心像素值: {img[100, 150]}")
    
    # 创建掩码
    h, w = img.shape[:2]
    mask = np.zeros((h+2, w+2), dtype=np.uint8)
    
    # 执行漫水填充
    seed_point = (150, 100)  # 圆心
    new_color = (255, 0, 0)  # 红色
    lo_diff = (5, 5, 5)      # 小容差
    up_diff = (5, 5, 5)
    flags = 4 | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    
    print(f"填充参数: 种子点={seed_point}, 新颜色={new_color}, 容差={lo_diff}")
    
    area, img_filled, mask_filled, rect = cv2.floodFill(
        img, mask, seed_point, new_color, lo_diff, up_diff, flags
    )
    
    print(f"填充结果:")
    print(f"  填充面积: {area} 像素")
    print(f"  边界矩形: {rect}")
    print(f"  圆心像素值: {img[100, 150]}")
    
    # 检查填充是否成功
    if area > 0 and not np.array_equal(img[100, 150], [200, 200, 200]):
        print("✓ 填充成功!")
        
        # 保存结果图像
        cv2.imwrite('flood_test_result.png', img)
        print("结果已保存为 'flood_test_result.png'")
    else:
        print("✗ 填充失败")
        print(f"预期颜色改变，但像素值仍为: {img[100, 150]}")

except ImportError as e:
    print(f"导入错误: {e}")
except Exception as e:
    print(f"执行错误: {e}")
    import traceback
    traceback.print_exc()