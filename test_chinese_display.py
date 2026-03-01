#!/usr/bin/env python3
"""
测试中文显示是否正常
运行此脚本验证matplotlib中文配置是否成功
"""

import matplotlib.pyplot as plt
import numpy as np
import platform

# 配置中文字体
system = platform.system()
if system == 'Darwin':  # macOS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'STHeiti']
elif system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
else:  # Linux
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Droid Sans Fallback', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("中文显示测试")
print("=" * 60)
print(f"检测到的操作系统: {system}")
print(f"配置的字体: {plt.rcParams['font.sans-serif']}")
print("\n正在生成测试图像...")

# 创建测试图像
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 测试1: 标题和标签
ax = axes[0, 0]
x = np.linspace(0, 2*np.pi, 100)
y = np.sin(x)
ax.plot(x, y)
ax.set_title('测试1: 中文标题')
ax.set_xlabel('横坐标（弧度）')
ax.set_ylabel('纵坐标（正弦值）')
ax.grid(True)

# 测试2: 文本注释
ax = axes[0, 1]
ax.plot([1, 2, 3, 4], [1, 4, 2, 3], 'ro-')
ax.text(2, 3, '这是中文文本注释', fontsize=12, 
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax.set_title('测试2: 文本注释')

# 测试3: 图例
ax = axes[1, 0]
ax.plot([1, 2, 3], [1, 2, 3], label='线条一')
ax.plot([1, 2, 3], [3, 2, 1], label='线条二')
ax.legend()
ax.set_title('测试3: 图例')

# 测试4: 统计文本（不使用monospace）
ax = axes[1, 1]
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
ax.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center')
ax.set_title('测试4: 统计文本')

plt.tight_layout()
plt.savefig('chinese_display_test.png', dpi=150, bbox_inches='tight')
print("\n测试图像已保存为 'chinese_display_test.png'")
print("\n请检查图像中的中文是否正常显示：")
print("  ✓ 如果所有中文都正常显示，说明配置成功！")
print("  ✗ 如果出现方框或乱码，请参考'中文显示问题解决方案.md'")
print("\n" + "=" * 60)

plt.show()
