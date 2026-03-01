#!/usr/bin/env python3
"""
完整测试脚本 - 验证所有中文显示修复
包括matplotlib和OpenCV的中文显示
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import platform

# 配置中文字体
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
    """在OpenCV图像上绘制中文文本"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    try:
        font = ImageFont.truetype(CHINESE_FONT_PATH, font_size)
    except:
        try:
            if system == 'Darwin':
                font = ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc', font_size)
            elif system == 'Windows':
                font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', font_size)
            else:
                font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', font_size)
        except:
            font = ImageFont.load_default()
    
    color_rgb = (color[2], color[1], color[0])
    draw.text(position, text, font=font, fill=color_rgb)
    
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


print("=" * 70)
print("完整中文显示测试")
print("=" * 70)
print(f"操作系统: {system}")
print(f"Matplotlib字体: {plt.rcParams['font.sans-serif']}")
print(f"OpenCV字体路径: {CHINESE_FONT_PATH}")
print("\n开始测试...\n")

# 创建测试图像
fig = plt.figure(figsize=(16, 10))

# 测试1: Matplotlib标题和标签
print("测试1: Matplotlib标题和标签...")
ax = fig.add_subplot(2, 3, 1)
x = np.linspace(0, 2*np.pi, 100)
y = np.sin(x)
ax.plot(x, y, 'b-', linewidth=2)
ax.set_title('测试1: 中文标题')
ax.set_xlabel('横坐标（弧度）')
ax.set_ylabel('纵坐标（正弦值）')
ax.grid(True, alpha=0.3)
print("  ✓ 完成")

# 测试2: Matplotlib文本注释
print("测试2: Matplotlib文本注释...")
ax = fig.add_subplot(2, 3, 2)
ax.plot([1, 2, 3, 4], [1, 4, 2, 3], 'ro-', linewidth=2, markersize=8)
ax.text(2.5, 3, '这是中文注释', fontsize=12, 
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
ax.set_title('测试2: 文本注释')
ax.grid(True, alpha=0.3)
print("  ✓ 完成")

# 测试3: Matplotlib图例
print("测试3: Matplotlib图例...")
ax = fig.add_subplot(2, 3, 3)
ax.plot([1, 2, 3], [1, 2, 3], 'b-', label='线条一', linewidth=2)
ax.plot([1, 2, 3], [3, 2, 1], 'r--', label='线条二', linewidth=2)
ax.legend(loc='best')
ax.set_title('测试3: 图例')
ax.grid(True, alpha=0.3)
print("  ✓ 完成")

# 测试4: Matplotlib统计文本（不使用monospace）
print("测试4: Matplotlib统计文本...")
ax = fig.add_subplot(2, 3, 4)
ax.axis('off')
stats_text = """统计信息测试

检测结果:
  - 总数: 10个
  - 类型A: 5个
  - 类型B: 3个
  - 类型C: 2个

平均值: 123.45
标准差: 12.34
"""
ax.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
ax.set_title('测试4: 统计文本')
print("  ✓ 完成")

# 测试5: OpenCV图像上的中文标签
print("测试5: OpenCV图像上的中文标签...")
ax = fig.add_subplot(2, 3, 5)

# 创建测试图像
img = np.ones((200, 300, 3), dtype=np.uint8) * 255

# 绘制一些形状
cv2.rectangle(img, (50, 50), (120, 120), (0, 255, 0), 2)
cv2.circle(img, (220, 85), 40, (255, 0, 0), 2)

# 使用PIL绘制中文标签
img = put_chinese_text(img, "矩形区域", (50, 30), font_size=16, color=(0, 255, 0))
img = put_chinese_text(img, "圆形区域", (180, 30), font_size=16, color=(255, 0, 0))
img = put_chinese_text(img, "检测结果", (100, 150), font_size=20, color=(0, 0, 255))

ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
ax.set_title('测试5: OpenCV中文标签')
ax.axis('off')
print("  ✓ 完成")

# 测试6: 综合测试
print("测试6: 综合测试...")
ax = fig.add_subplot(2, 3, 6)

# 创建更复杂的测试图像
img2 = np.ones((200, 300, 3), dtype=np.uint8) * 240

# 绘制缺陷类型示例
defect_types = [
    ("断路", (50, 40), (0, 0, 255)),
    ("短路", (50, 80), (255, 0, 0)),
    ("焊点异常", (50, 120), (0, 255, 255)),
    ("划痕", (50, 160), (255, 0, 255))
]

for dtype, pos, color in defect_types:
    # 绘制色块
    x, y = pos
    cv2.rectangle(img2, (x-20, y-10), (x-5, y+5), color, -1)
    # 添加中文标签
    img2 = put_chinese_text(img2, dtype, pos, font_size=14, color=color)

# 添加标题
img2 = put_chinese_text(img2, "缺陷类型分类", (80, 10), font_size=18, color=(0, 0, 0))

ax.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
ax.set_title('测试6: 综合示例')
ax.axis('off')
print("  ✓ 完成")

plt.tight_layout()
plt.savefig('complete_chinese_test.png', dpi=150, bbox_inches='tight')
print("\n" + "=" * 70)
print("测试完成！")
print("=" * 70)
print("\n结果图已保存为 'complete_chinese_test.png'")
print("\n请检查图像中的中文是否正常显示：")
print("  ✓ 测试1-4: Matplotlib中的中文（标题、标签、注释、统计文本）")
print("  ✓ 测试5-6: OpenCV图像上的中文标签")
print("\n如果所有中文都正常显示，说明修复成功！")
print("\n注意：")
print("  - 如果看到 IMK 错误（macOS），可以忽略，不影响功能")
print("  - 如果仍有乱码，请运行: rm -rf ~/.matplotlib 清除缓存")
print("\n" + "=" * 70)

plt.show()
