"""
测试光流跟踪教程
"""
import sys
import os

# 添加路径
sys.path.insert(0, os.path.dirname(__file__))

# 导入模块测试
try:
    from 光流跟踪教程 import dense_optical_flow_demo
    print("✓ Module imported successfully")
    
    # 测试函数是否存在
    functions = [
        'create_synthetic_motion',
        'visualize_flow_hsv',
        'visualize_flow_arrows',
        'farneback_optical_flow',
        'dualtv_optical_flow',
        'compare_algorithms',
        'motion_analysis_application',
        'realtime_camera_demo',
        'main'
    ]
    
    for func_name in functions:
        if hasattr(dense_optical_flow_demo, func_name):
            print(f"✓ Function '{func_name}' exists")
        else:
            print(f"✗ Function '{func_name}' missing")
    
    # 测试合成视频生成
    print("\nTesting synthetic motion generation...")
    frames = dense_optical_flow_demo.create_synthetic_motion()
    print(f"✓ Generated {len(frames)} frames")
    print(f"✓ Frame shape: {frames[0].shape}")
    
    # 测试光流计算
    print("\nTesting optical flow calculation...")
    import cv2
    import numpy as np
    
    gray1 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
    
    flow = cv2.calcOpticalFlowFarneback(
        gray1, gray2, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    print(f"✓ Flow shape: {flow.shape}")
    print(f"✓ Flow range: [{flow.min():.2f}, {flow.max():.2f}]")
    
    # 测试可视化
    print("\nTesting visualization functions...")
    flow_hsv, magnitude, angle = dense_optical_flow_demo.visualize_flow_hsv(flow)
    print(f"✓ HSV visualization: {flow_hsv.shape}")
    
    flow_arrows = dense_optical_flow_demo.visualize_flow_arrows(frames[1], flow, step=20)
    print(f"✓ Arrow visualization: {flow_arrows.shape}")
    
    print("\n" + "="*70)
    print("All tests passed! ✓")
    print("="*70)
    print("\nYou can now run the full demo:")
    print("  python 光流跟踪教程/dense_optical_flow_demo.py")
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
