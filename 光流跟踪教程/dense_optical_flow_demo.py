"""
稠密光流法跟踪教学Demo
======================

应用场景：
    光流法用于估计视频中每个像素的运动方向和速度
    稠密光流计算图像中所有像素的光流
    
核心算法：
    1. Farneback算法 - 多项式展开
    2. DualTVL1算法 - 变分法
    
数据流分析：
    连续帧 → 光流计算 → 运动场可视化 → 应用分析

原理说明：
    光流基于亮度恒定假设：
    I(x, y, t) = I(x+dx, y+dy, t+dt)
    
    通过泰勒展开得到光流约束方程：
    Ix·u + Iy·v + It = 0
    其中(u,v)是光流向量

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 检查是否有optflow模块
HAS_OPTFLOW = hasattr(cv2, 'optflow')
if not HAS_OPTFLOW:
    print("WARNING: cv2.optflow module not found!")
    print("DualTVL1 algorithm will not be available.")
    print("To enable it, install: pip install opencv-contrib-python")
    print("Note: You may need to uninstall opencv-python first\n")

# 设置matplotlib支持中文显示
import platform
system = platform.system()
if system == 'Darwin':  # macOS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'STHeiti']
elif system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
else:  # Linux
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Droid Sans Fallback']
plt.rcParams['axes.unicode_minus'] = False


def create_synthetic_motion():
    """
    创建合成运动视频用于演示
    """
    print("\n" + "="*70)
    print("Creating Synthetic Motion Video")
    print("="*70)
    
    frames = []
    num_frames = 30
    
    for i in range(num_frames):
        # 创建背景
        frame = np.ones((400, 600, 3), dtype=np.uint8) * 200
        
        # 运动物体1：水平移动
        x1 = 50 + i * 15
        cv2.circle(frame, (x1, 100), 30, (255, 0, 0), -1)
        
        # 运动物体2：垂直移动
        y2 = 50 + i * 10
        cv2.rectangle(frame, (300, y2), (350, y2+40), (0, 255, 0), -1)
        
        # 运动物体3：旋转
        angle = i * 12
        center = (500, 200)
        radius = 50
        x3 = int(center[0] + radius * np.cos(np.radians(angle)))
        y3 = int(center[1] + radius * np.sin(np.radians(angle)))
        cv2.circle(frame, (x3, y3), 20, (0, 0, 255), -1)
        
        frames.append(frame)
    
    print(f"  - Generated {len(frames)} frames")
    return frames


def visualize_flow_hsv(flow):
    """
    使用HSV颜色空间可视化光流
    
    H (色调): 运动方向
    S (饱和度): 固定为255
    V (亮度): 运动速度
    """
    # 计算光流的极坐标表示
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    
    # 创建HSV图像
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    
    # H: 角度 (0-180度)
    hsv[..., 0] = angle * 180 / np.pi / 2
    
    # S: 饱和度 (固定为255)
    hsv[..., 1] = 255
    
    # V: 速度 (归一化到0-255)
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    
    # 转换为BGR
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return bgr, magnitude, angle


def visualize_flow_arrows(frame, flow, step=16):
    """
    使用箭头可视化光流
    
    参数:
        frame: 原始帧
        flow: 光流场
        step: 箭头间隔
    """
    h, w = frame.shape[:2]
    y, x = np.mgrid[step/2:h:step, step/2:w:step].astype(int)
    
    # 创建可视化图像
    vis = frame.copy()
    
    # 绘制箭头
    for i in range(y.shape[0]):
        for j in range(x.shape[1]):
            # 获取当前位置
            yi = y[i, j]
            xj = x[i, j]
            
            # 确保索引在范围内
            if yi >= h or xj >= w:
                continue
            
            # 获取光流向量
            fx = flow[yi, xj, 0]
            fy = flow[yi, xj, 1]
            
            # 起点
            pt1 = (int(xj), int(yi))
            # 终点
            pt2 = (int(xj + fx), int(yi + fy))
            
            # 计算速度
            speed = np.sqrt(fx**2 + fy**2)
            
            # 根据速度选择颜色
            if speed > 1:
                color = (0, 255, 0)  # 绿色
                thickness = 2
            else:
                color = (200, 200, 200)  # 灰色
                thickness = 1
            
            # 绘制箭头
            cv2.arrowedLine(vis, pt1, pt2, color, thickness, tipLength=0.3)
    
    return vis


def farneback_optical_flow():
    """
    Farneback稠密光流算法演示
    """
    print("\n" + "="*70)
    print("Method 1: Farneback Optical Flow")
    print("="*70)
    
    print("\nAlgorithm: Polynomial expansion based")
    print("Features:")
    print("  - Fast computation")
    print("  - Good for real-time applications")
    print("  - Moderate accuracy")
    
    # 创建合成视频
    frames = create_synthetic_motion()
    
    # 选择几帧进行演示
    frame_indices = [10, 11, 12]
    
    results = []
    for i in range(len(frame_indices) - 1):
        idx1 = frame_indices[i]
        idx2 = frame_indices[i + 1]
        
        # 转换为灰度图
        prev_gray = cv2.cvtColor(frames[idx1], cv2.COLOR_BGR2GRAY)
        next_gray = cv2.cvtColor(frames[idx2], cv2.COLOR_BGR2GRAY)
        
        # 计算Farneback光流
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, next_gray,
            None,
            pyr_scale=0.5,      # 金字塔缩放比例
            levels=3,           # 金字塔层数
            winsize=15,         # 窗口大小
            iterations=3,       # 迭代次数
            poly_n=5,           # 多项式展开的邻域大小
            poly_sigma=1.2,     # 高斯标准差
            flags=0
        )
        
        # 可视化
        flow_hsv, magnitude, angle = visualize_flow_hsv(flow)
        flow_arrows = visualize_flow_arrows(frames[idx2], flow, step=20)
        
        # 统计信息
        avg_magnitude = np.mean(magnitude)
        max_magnitude = np.max(magnitude)
        
        results.append({
            'frame1': frames[idx1],
            'frame2': frames[idx2],
            'flow': flow,
            'flow_hsv': flow_hsv,
            'flow_arrows': flow_arrows,
            'avg_mag': avg_magnitude,
            'max_mag': max_magnitude
        })
        
        print(f"\n  Frame {idx1}→{idx2}:")
        print(f"    - Average motion: {avg_magnitude:.2f} pixels")
        print(f"    - Maximum motion: {max_magnitude:.2f} pixels")
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    
    for i, res in enumerate(results):
        # 原始帧
        plt.subplot(3, 4, i*4 + 1)
        plt.imshow(cv2.cvtColor(res['frame1'], cv2.COLOR_BGR2RGB))
        plt.title(f'Frame t={frame_indices[i]}')
        plt.axis('off')
        
        # 下一帧
        plt.subplot(3, 4, i*4 + 2)
        plt.imshow(cv2.cvtColor(res['frame2'], cv2.COLOR_BGR2RGB))
        plt.title(f'Frame t={frame_indices[i+1]}')
        plt.axis('off')
        
        # HSV可视化
        plt.subplot(3, 4, i*4 + 3)
        plt.imshow(cv2.cvtColor(res['flow_hsv'], cv2.COLOR_BGR2RGB))
        plt.title(f'Flow (HSV)\nAvg: {res["avg_mag"]:.1f}px')
        plt.axis('off')
        
        # 箭头可视化
        plt.subplot(3, 4, i*4 + 4)
        plt.imshow(cv2.cvtColor(res['flow_arrows'], cv2.COLOR_BGR2RGB))
        plt.title(f'Flow (Arrows)\nMax: {res["max_mag"]:.1f}px')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('farneback_optical_flow.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nResult saved as 'farneback_optical_flow.png'")


def dualtv_optical_flow():
    """
    DualTVL1稠密光流算法演示
    """
    print("\n" + "="*70)
    print("Method 2: DualTVL1 Optical Flow")
    print("="*70)
    
    if not HAS_OPTFLOW:
        print("\nERROR: DualTVL1 requires opencv-contrib-python")
        print("Install it with: pip install opencv-contrib-python")
        print("(You may need to uninstall opencv-python first)")
        return
    
    print("\nAlgorithm: Variational method (Total Variation L1)")
    print("Features:")
    print("  - High accuracy")
    print("  - Better for large displacements")
    print("  - Slower computation")
    
    # 创建合成视频
    frames = create_synthetic_motion()
    
    # 创建DualTVL1光流对象
    optical_flow = cv2.optflow.DualTVL1OpticalFlow_create()
    
    # 选择几帧进行演示
    idx1, idx2 = 15, 16
    
    # 转换为灰度图
    prev_gray = cv2.cvtColor(frames[idx1], cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(frames[idx2], cv2.COLOR_BGR2GRAY)
    
    # 计算DualTVL1光流
    flow = optical_flow.calc(prev_gray, next_gray, None)
    
    # 可视化
    flow_hsv, magnitude, angle = visualize_flow_hsv(flow)
    flow_arrows = visualize_flow_arrows(frames[idx2], flow, step=20)
    
    # 统计信息
    avg_magnitude = np.mean(magnitude)
    max_magnitude = np.max(magnitude)
    
    print(f"\n  Frame {idx1}→{idx2}:")
    print(f"    - Average motion: {avg_magnitude:.2f} pixels")
    print(f"    - Maximum motion: {max_magnitude:.2f} pixels")
    
    # 可视化
    fig = plt.figure(figsize=(16, 8))
    
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(frames[idx1], cv2.COLOR_BGR2RGB))
    plt.title(f'Frame t={idx1}')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(frames[idx2], cv2.COLOR_BGR2RGB))
    plt.title(f'Frame t={idx2}')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(flow_hsv, cv2.COLOR_BGR2RGB))
    plt.title(f'Flow (HSV)\nAvg: {avg_magnitude:.1f}px')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(flow_arrows, cv2.COLOR_BGR2RGB))
    plt.title(f'Flow (Arrows)\nMax: {max_magnitude:.1f}px')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    # 显示水平分量
    plt.imshow(flow[..., 0], cmap='RdBu')
    plt.title('Horizontal Flow (u)')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    # 显示垂直分量
    plt.imshow(flow[..., 1], cmap='RdBu')
    plt.title('Vertical Flow (v)')
    plt.colorbar()
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('dualtv_optical_flow.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nResult saved as 'dualtv_optical_flow.png'")


def compare_algorithms():
    """
    比较Farneback和DualTVL1算法
    """
    print("\n" + "="*70)
    print("Algorithm Comparison: Farneback vs DualTVL1")
    print("="*70)
    
    if not HAS_OPTFLOW:
        print("\nERROR: Comparison requires opencv-contrib-python for DualTVL1")
        print("Install it with: pip install opencv-contrib-python")
        print("Running Farneback-only demo instead...\n")
        farneback_optical_flow()
        return
    
    # 创建合成视频
    frames = create_synthetic_motion()
    
    idx1, idx2 = 15, 16
    prev_gray = cv2.cvtColor(frames[idx1], cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(frames[idx2], cv2.COLOR_BGR2GRAY)
    
    # Farneback
    import time
    start = time.time()
    flow_farneback = cv2.calcOpticalFlowFarneback(
        prev_gray, next_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    time_farneback = time.time() - start
    
    # DualTVL1
    optical_flow = cv2.optflow.DualTVL1OpticalFlow_create()
    start = time.time()
    flow_dualtv = optical_flow.calc(prev_gray, next_gray, None)
    time_dualtv = time.time() - start
    
    # 可视化
    flow_hsv_fb, mag_fb, _ = visualize_flow_hsv(flow_farneback)
    flow_hsv_tv, mag_tv, _ = visualize_flow_hsv(flow_dualtv)
    
    print(f"\nFarneback:")
    print(f"  - Time: {time_farneback*1000:.1f} ms")
    print(f"  - Avg magnitude: {np.mean(mag_fb):.2f} px")
    print(f"  - Max magnitude: {np.max(mag_fb):.2f} px")
    
    print(f"\nDualTVL1:")
    print(f"  - Time: {time_dualtv*1000:.1f} ms")
    print(f"  - Avg magnitude: {np.mean(mag_tv):.2f} px")
    print(f"  - Max magnitude: {np.max(mag_tv):.2f} px")
    
    # 可视化对比
    fig = plt.figure(figsize=(16, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(frames[idx1], cv2.COLOR_BGR2RGB))
    plt.title('Original Frame')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(flow_hsv_fb, cv2.COLOR_BGR2RGB))
    plt.title(f'Farneback\nTime: {time_farneback*1000:.1f}ms')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(flow_hsv_tv, cv2.COLOR_BGR2RGB))
    plt.title(f'DualTVL1\nTime: {time_dualtv*1000:.1f}ms')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(mag_fb, cmap='hot')
    plt.title(f'Farneback Magnitude\nAvg: {np.mean(mag_fb):.1f}px')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(mag_tv, cmap='hot')
    plt.title(f'DualTVL1 Magnitude\nAvg: {np.mean(mag_tv):.1f}px')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    # 差异图
    diff = np.abs(mag_fb - mag_tv)
    plt.imshow(diff, cmap='viridis')
    plt.title(f'Magnitude Difference\nMean: {np.mean(diff):.2f}px')
    plt.colorbar()
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('光流跟踪教程/algorithm_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nResult saved as '光流跟踪教程/algorithm_comparison.png'")


def motion_analysis_application():
    """
    应用案例：运动分析
    """
    print("\n" + "="*70)
    print("Application: Motion Analysis")
    print("="*70)
    
    print("\nAnalyzing motion patterns in video...")
    
    # 创建合成视频
    frames = create_synthetic_motion()
    
    # 分析整个视频的运动
    motion_history = []
    
    for i in range(len(frames) - 1):
        prev_gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        next_gray = cv2.cvtColor(frames[i+1], cv2.COLOR_BGR2GRAY)
        
        # 计算光流
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, next_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        # 计算运动统计
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        motion_history.append({
            'frame': i,
            'avg_magnitude': np.mean(magnitude),
            'max_magnitude': np.max(magnitude),
            'motion_pixels': np.sum(magnitude > 1.0),
            'total_pixels': magnitude.size
        })
    
    # 可视化运动趋势
    fig = plt.figure(figsize=(16, 10))
    
    # 平均运动幅度
    plt.subplot(2, 2, 1)
    avg_mags = [m['avg_magnitude'] for m in motion_history]
    plt.plot(avg_mags, 'b-', linewidth=2)
    plt.xlabel('Frame')
    plt.ylabel('Average Motion (pixels)')
    plt.title('Average Motion Over Time')
    plt.grid(True, alpha=0.3)
    
    # 最大运动幅度
    plt.subplot(2, 2, 2)
    max_mags = [m['max_magnitude'] for m in motion_history]
    plt.plot(max_mags, 'r-', linewidth=2)
    plt.xlabel('Frame')
    plt.ylabel('Maximum Motion (pixels)')
    plt.title('Maximum Motion Over Time')
    plt.grid(True, alpha=0.3)
    
    # 运动像素比例
    plt.subplot(2, 2, 3)
    motion_ratios = [m['motion_pixels'] / m['total_pixels'] * 100 
                     for m in motion_history]
    plt.plot(motion_ratios, 'g-', linewidth=2)
    plt.xlabel('Frame')
    plt.ylabel('Motion Pixels (%)')
    plt.title('Percentage of Moving Pixels')
    plt.grid(True, alpha=0.3)
    
    # 示例帧的光流可视化
    plt.subplot(2, 2, 4)
    idx = 15
    prev_gray = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(frames[idx+1], cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, next_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    flow_hsv, _, _ = visualize_flow_hsv(flow)
    plt.imshow(cv2.cvtColor(flow_hsv, cv2.COLOR_BGR2RGB))
    plt.title(f'Sample Flow Visualization (Frame {idx})')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('motion_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n  - Analyzed {len(motion_history)} frame transitions")
    print(f"  - Average motion: {np.mean(avg_mags):.2f} pixels")
    print(f"  - Peak motion: {np.max(max_mags):.2f} pixels")
    print(f"  - Avg moving pixels: {np.mean(motion_ratios):.1f}%")
    print("\nResult saved as '光流跟踪教程/motion_analysis.png'")


def realtime_camera_demo():
    """
    实时摄像头光流演示
    """
    print("\n" + "="*70)
    print("Real-time Camera Optical Flow Demo")
    print("="*70)
    
    print("\nOpening camera...")
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 's' to switch visualization mode")
    if HAS_OPTFLOW:
        print("  - Press 'a' to switch algorithm")
    else:
        print("  - (DualTVL1 not available - install opencv-contrib-python)")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Cannot open camera")
        print("Please check:")
        print("  1. Camera is connected")
        print("  2. Camera permissions are granted")
        print("  3. No other application is using the camera")
        return
    
    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # 读取第一帧
    ret, prev_frame = cap.read()
    if not ret:
        print("ERROR: Cannot read from camera")
        cap.release()
        return
    
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    
    # 创建DualTVL1对象（如果可用）
    optical_flow_tv = None
    if HAS_OPTFLOW:
        optical_flow_tv = cv2.optflow.DualTVL1OpticalFlow_create()
    
    # 可视化模式: 0=HSV, 1=Arrows, 2=Magnitude
    vis_mode = 0
    # 算法: 0=Farneback, 1=DualTVL1
    algorithm = 0
    
    print("\nCamera opened successfully!")
    print("Starting optical flow tracking...\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 计算光流
        if algorithm == 0 or not HAS_OPTFLOW:  # Farneback
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            algo_name = "Farneback"
        else:  # DualTVL1
            flow = optical_flow_tv.calc(prev_gray, gray, None)
            algo_name = "DualTVL1"
        
        # 计算运动统计
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        avg_motion = np.mean(magnitude)
        max_motion = np.max(magnitude)
        
        # 可视化
        if vis_mode == 0:  # HSV
            vis, _, _ = visualize_flow_hsv(flow)
            mode_name = "HSV"
        elif vis_mode == 1:  # Arrows
            vis = visualize_flow_arrows(frame, flow, step=16)
            mode_name = "Arrows"
        else:  # Magnitude
            mag_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            vis = cv2.applyColorMap(mag_norm, cv2.COLORMAP_JET)
            mode_name = "Magnitude"
        
        # 添加信息文本
        if HAS_OPTFLOW:
            cv2.putText(vis, f"Algorithm: {algo_name} (Press 'a')", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            cv2.putText(vis, f"Algorithm: {algo_name} (only)", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"Mode: {mode_name} (Press 's')", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"Avg Motion: {avg_motion:.2f} px", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"Max Motion: {max_motion:.2f} px", 
                   (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, "Press 'q' to quit", 
                   (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 显示
        cv2.imshow('Dense Optical Flow', vis)
        
        # 更新前一帧
        prev_gray = gray.copy()
        frame_count += 1
        
        # 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            vis_mode = (vis_mode + 1) % 3
            print(f"Switched to visualization mode: {['HSV', 'Arrows', 'Magnitude'][vis_mode]}")
        elif key == ord('a') and HAS_OPTFLOW:
            algorithm = (algorithm + 1) % 2
            print(f"Switched to algorithm: {['Farneback', 'DualTVL1'][algorithm]}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nProcessed {frame_count} frames")
    print("Camera closed")


def main():
    """
    主函数：运行所有演示
    """
    print("\n" + "="*70)
    print("Dense Optical Flow Tutorial")
    print("="*70)
    print("\nThis tutorial demonstrates:")
    print("  1. Farneback optical flow algorithm")
    if HAS_OPTFLOW:
        print("  2. DualTVL1 optical flow algorithm")
        print("  3. Algorithm comparison")
    else:
        print("  2. DualTVL1 optical flow algorithm (NOT AVAILABLE)")
        print("  3. Algorithm comparison (NOT AVAILABLE)")
        print("\n  NOTE: Install opencv-contrib-python to enable DualTVL1")
    print("  4. Motion analysis application")
    print("  5. Real-time camera demo")
    
    while True:
        print("\n" + "="*70)
        print("Select Demo:")
        print("="*70)
        print("  1. Farneback Optical Flow")
        if HAS_OPTFLOW:
            print("  2. DualTVL1 Optical Flow")
            print("  3. Algorithm Comparison")
        else:
            print("  2. DualTVL1 Optical Flow (requires opencv-contrib-python)")
            print("  3. Algorithm Comparison (requires opencv-contrib-python)")
        print("  4. Motion Analysis Application")
        print("  5. Real-time Camera Demo")
        print("  6. Run All Demos (except camera)")
        print("  0. Exit")
        
        choice = input("\nEnter your choice (0-6): ").strip()
        
        if choice == '1':
            farneback_optical_flow()
        elif choice == '2':
            dualtv_optical_flow()
        elif choice == '3':
            compare_algorithms()
        elif choice == '4':
            motion_analysis_application()
        elif choice == '5':
            realtime_camera_demo()
        elif choice == '6':
            print("\nRunning all demos...")
            farneback_optical_flow()
            if HAS_OPTFLOW:
                dualtv_optical_flow()
                compare_algorithms()
            motion_analysis_application()
            print("\n" + "="*70)
            print("All demos completed!")
            print("="*70)
        elif choice == '0':
            print("\nExiting tutorial. Goodbye!")
            break
        else:
            print("\nInvalid choice. Please try again.")


if __name__ == "__main__":
    main()
