"""
稀疏光流法跟踪教学Demo
======================

应用场景：
    稀疏光流只计算图像中特征点的光流
    适用于目标跟踪、相机姿态估计、SLAM等
    
核心算法：
    Lucas-Kanade (LK) 算法
    
数据流分析：
    特征点检测 → 光流计算 → 特征点跟踪 → 轨迹分析

原理说明：
    Lucas-Kanade假设：
    1. 亮度恒定
    2. 小运动
    3. 空间一致性（局部窗口内运动相同）
    
    通过最小二乘法求解局部窗口的光流

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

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
    num_frames = 50
    
    for i in range(num_frames):
        # 创建背景
        frame = np.ones((400, 600, 3), dtype=np.uint8) * 200
        
        # 添加网格背景纹理（更多特征点）
        for y in range(0, 400, 30):
            cv2.line(frame, (0, y), (600, y), (150, 150, 150), 1)
        for x in range(0, 600, 30):
            cv2.line(frame, (x, 0), (x, 400), (150, 150, 150), 1)
        
        # 添加随机特征点
        np.random.seed(42)
        for _ in range(80):
            x = np.random.randint(0, 600)
            y = np.random.randint(0, 400)
            cv2.circle(frame, (x, y), 3, (100, 100, 100), -1)
        
        # 运动物体1：圆形轨迹（带特征点）
        angle = i * 7.2  # 度
        center_x = 300 + int(100 * np.cos(np.radians(angle)))
        center_y = 200 + int(100 * np.sin(np.radians(angle)))
        cv2.circle(frame, (center_x, center_y), 30, (255, 0, 0), -1)
        # 添加多个特征点
        cv2.circle(frame, (center_x, center_y), 5, (255, 255, 255), -1)
        cv2.circle(frame, (center_x-10, center_y-10), 3, (255, 255, 255), -1)
        cv2.circle(frame, (center_x+10, center_y-10), 3, (255, 255, 255), -1)
        cv2.circle(frame, (center_x-10, center_y+10), 3, (255, 255, 255), -1)
        cv2.circle(frame, (center_x+10, center_y+10), 3, (255, 255, 255), -1)
        
        # 运动物体2：水平移动（带角点）
        x2 = 50 + i * 10
        if x2 > 600:
            x2 = x2 % 600
        cv2.rectangle(frame, (x2, 100), (x2+50, 150), (0, 255, 0), -1)
        # 添加角点特征
        cv2.circle(frame, (x2+5, 105), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x2+45, 105), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x2+5, 145), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x2+45, 145), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x2+25, 125), 4, (255, 255, 255), -1)
        
        # 运动物体3：垂直移动（三角形带特征）
        y3 = 50 + i * 6
        if y3 > 400:
            y3 = y3 % 400
        pts = np.array([[500, y3], [530, y3+40], [470, y3+40]], np.int32)
        cv2.fillPoly(frame, [pts], (0, 0, 255))
        # 添加顶点特征
        cv2.circle(frame, (500, y3), 4, (255, 255, 255), -1)
        cv2.circle(frame, (530, y3+40), 4, (255, 255, 255), -1)
        cv2.circle(frame, (470, y3+40), 4, (255, 255, 255), -1)
        cv2.circle(frame, (500, y3+20), 3, (255, 255, 255), -1)
        
        frames.append(frame)
    
    print(f"  - Generated {len(frames)} frames with enhanced features")
    return frames


def lucas_kanade_basic():
    """
    Lucas-Kanade稀疏光流基础演示
    """
    print("\n" + "="*70)
    print("Lucas-Kanade Sparse Optical Flow - Basic Demo")
    print("="*70)
    
    print("\nAlgorithm: Lucas-Kanade")
    print("Features:")
    print("  - Tracks specific feature points")
    print("  - Fast computation")
    print("  - Good for object tracking")
    
    # 创建合成视频
    frames = create_synthetic_motion()
    
    # 选择第一帧
    old_frame = frames[0]
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    
    # Shi-Tomasi角点检测参数
    feature_params = dict(
        maxCorners=200,      # 增加最大角点数
        qualityLevel=0.2,    # 降低质量要求以获得更多点
        minDistance=7,       # 最小距离
        blockSize=7          # 块大小
    )
    
    # Lucas-Kanade光流参数
    lk_params = dict(
        winSize=(15, 15),           # 窗口大小
        maxLevel=2,                  # 金字塔层数
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
    )
    
    # 检测初始特征点
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
    
    print(f"\nDetected {len(p0)} initial feature points")
    
    # 创建随机颜色用于绘制轨迹
    color = np.random.randint(0, 255, (len(p0), 3))
    
    # 创建轨迹图像
    mask = np.zeros_like(old_frame)
    
    # 选择几帧进行演示
    demo_frames = [0, 10, 20, 30, 40]
    results = []
    
    for frame_idx in demo_frames[1:]:
        frame = frames[frame_idx]
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 计算光流
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            old_gray, frame_gray, p0, None, **lk_params
        )
        
        # 选择好的点
        if p1 is not None and st is not None:
            good_new = p1[st == 1]
            good_old = p0[st == 1]
        else:
            good_new = np.array([])
            good_old = np.array([])
        
        # 绘制轨迹
        vis_frame = frame.copy()
        for i, (new, old) in enumerate(zip(good_new, good_old)):
            a, b = new.ravel()
            c, d = old.ravel()
            a, b, c, d = int(a), int(b), int(c), int(d)
            
            # 绘制轨迹线
            mask = cv2.line(mask, (a, b), (c, d), color[i].tolist(), 2)
            # 绘制当前点
            vis_frame = cv2.circle(vis_frame, (a, b), 5, color[i].tolist(), -1)
        
        vis = cv2.add(vis_frame, mask)
        
        # 计算平均误差
        avg_error = 0
        if err is not None and st is not None and len(err[st == 1]) > 0:
            avg_error = np.mean(err[st == 1])
        
        results.append({
            'frame_idx': frame_idx,
            'frame': frame,
            'vis': vis,
            'num_tracked': len(good_new),
            'avg_error': avg_error
        })
        
        print(f"  Frame {frame_idx}: Tracked {len(good_new)} points, "
              f"Avg error: {results[-1]['avg_error']:.2f}")
        
        # 更新
        old_gray = frame_gray.copy()
        p0 = good_new.reshape(-1, 1, 2)
        
        # 如果特征点太少，重新检测
        if len(p0) < 20:
            print(f"  Warning: Only {len(p0)} points left, re-detecting features...")
            p0_new = cv2.goodFeaturesToTrack(frame_gray, mask=None, **feature_params)
            if p0_new is not None:
                p0 = p0_new
                print(f"  Re-detected {len(p0)} new feature points")
    
    # 可视化
    fig = plt.figure(figsize=(18, 10))
    
    for i, res in enumerate(results):
        # 原始帧
        plt.subplot(2, len(results), i + 1)
        plt.imshow(cv2.cvtColor(res['frame'], cv2.COLOR_BGR2RGB))
        plt.title(f"Frame {res['frame_idx']}")
        plt.axis('off')
        
        # 跟踪结果
        plt.subplot(2, len(results), len(results) + i + 1)
        plt.imshow(cv2.cvtColor(res['vis'], cv2.COLOR_BGR2RGB))
        plt.title(f"Tracked: {res['num_tracked']} points\n"
                 f"Error: {res['avg_error']:.2f}")
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('sparse_optical_flow_basic.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nResult saved as '光流跟踪教程/sparse_optical_flow_basic.png'")



def object_tracking_demo():
    """
    目标跟踪应用演示
    """
    print("\n" + "="*70)
    print("Application: Object Tracking with Sparse Optical Flow")
    print("="*70)
    
    frames = create_synthetic_motion()
    
    # 初始化
    old_frame = frames[0]
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    
    # 手动选择ROI中的特征点（模拟目标选择）
    # 这里我们选择圆形物体周围的区域
    roi_mask = np.zeros_like(old_gray)
    cv2.circle(roi_mask, (400, 200), 50, 255, -1)
    
    feature_params = dict(maxCorners=20, qualityLevel=0.3, minDistance=7, blockSize=7)
    lk_params = dict(winSize=(15, 15), maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    
    # 在ROI中检测特征点
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=roi_mask, **feature_params)
    
    print(f"\nTracking object with {len(p0)} feature points")
    
    # 跟踪历史
    trajectories = [deque(maxlen=30) for _ in range(len(p0))]
    
    results = []
    for i in range(0, len(frames), 5):
        frame = frames[i]
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 计算光流
        p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
        
        if p1 is not None and st is not None:
            good_new = p1[st == 1]
            good_old = p0[st == 1]
            
            # 更新轨迹
            for j, (new, old) in enumerate(zip(good_new, good_old)):
                a, b = new.ravel()
                trajectories[j].append((int(a), int(b)))
            
            # 计算目标中心
            if len(good_new) > 0:
                center_x = int(np.mean(good_new[:, 0]))
                center_y = int(np.mean(good_new[:, 1]))
                
                # 绘制
                vis = frame.copy()
                
                # 绘制特征点
                for pt in good_new:
                    x, y = pt.ravel()
                    cv2.circle(vis, (int(x), int(y)), 5, (0, 255, 0), -1)
                
                # 绘制轨迹
                for traj in trajectories:
                    if len(traj) > 1:
                        pts = np.array(list(traj), np.int32).reshape((-1, 1, 2))
                        cv2.polylines(vis, [pts], False, (0, 255, 255), 2)
                
                # 绘制边界框
                if len(good_new) > 3:
                    x_min = int(np.min(good_new[:, 0])) - 10
                    x_max = int(np.max(good_new[:, 0])) + 10
                    y_min = int(np.min(good_new[:, 1])) - 10
                    y_max = int(np.max(good_new[:, 1])) + 10
                    cv2.rectangle(vis, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
                
                # 绘制中心点
                cv2.circle(vis, (center_x, center_y), 8, (0, 0, 255), -1)
                cv2.putText(vis, f'Center: ({center_x}, {center_y})', 
                           (center_x + 15, center_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                results.append({
                    'frame_idx': i,
                    'vis': vis,
                    'num_points': len(good_new),
                    'center': (center_x, center_y)
                })
                
                # 更新
                old_gray = frame_gray.copy()
                p0 = good_new.reshape(-1, 1, 2)
        else:
            # 如果跟踪失败，跳过这一帧
            print(f"  Frame {i}: Tracking failed, skipping...")
            continue
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    
    for i, res in enumerate(results[:6]):
        plt.subplot(2, 3, i + 1)
        plt.imshow(cv2.cvtColor(res['vis'], cv2.COLOR_BGR2RGB))
        plt.title(f"Frame {res['frame_idx']}\n"
                 f"Points: {res['num_points']}, Center: {res['center']}")
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('object_tracking_sparse.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nTracked object through {len(results)} frames")
    print("Result saved as '光流跟踪教程/object_tracking_sparse.png'")


def compare_dense_vs_sparse():
    """
    对比稠密光流和稀疏光流
    """
    print("\n" + "="*70)
    print("Comparison: Dense vs Sparse Optical Flow")
    print("="*70)
    
    frames = create_synthetic_motion()
    
    # 选择两帧
    frame1 = frames[10]
    frame2 = frames[11]
    
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    
    import time
    
    # 1. 稠密光流 (Farneback)
    print("\nComputing Dense Optical Flow (Farneback)...")
    start = time.time()
    flow_dense = cv2.calcOpticalFlowFarneback(
        gray1, gray2, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    time_dense = time.time() - start
    
    # 可视化稠密光流
    magnitude_dense, angle_dense = cv2.cartToPolar(flow_dense[..., 0], flow_dense[..., 1])
    hsv_dense = np.zeros((flow_dense.shape[0], flow_dense.shape[1], 3), dtype=np.uint8)
    hsv_dense[..., 0] = angle_dense * 180 / np.pi / 2
    hsv_dense[..., 1] = 255
    hsv_dense[..., 2] = cv2.normalize(magnitude_dense, None, 0, 255, cv2.NORM_MINMAX)
    flow_vis_dense = cv2.cvtColor(hsv_dense, cv2.COLOR_HSV2BGR)
    
    # 统计
    num_pixels_dense = flow_dense.shape[0] * flow_dense.shape[1]
    avg_magnitude_dense = np.mean(magnitude_dense)
    
    print(f"  - Time: {time_dense*1000:.1f} ms")
    print(f"  - Computed flow for: {num_pixels_dense} pixels")
    print(f"  - Average magnitude: {avg_magnitude_dense:.2f} px")
    
    # 2. 稀疏光流 (Lucas-Kanade)
    print("\nComputing Sparse Optical Flow (Lucas-Kanade)...")
    
    # 检测特征点
    feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
    p0 = cv2.goodFeaturesToTrack(gray1, mask=None, **feature_params)
    
    start = time.time()
    lk_params = dict(winSize=(15, 15), maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    p1, st, err = cv2.calcOpticalFlowPyrLK(gray1, gray2, p0, None, **lk_params)
    time_sparse = time.time() - start
    
    # 可视化稀疏光流
    flow_vis_sparse = cv2.cvtColor(gray2, cv2.COLOR_GRAY2BGR)
    if p1 is not None:
        good_new = p1[st == 1]
        good_old = p0[st == 1]
        
        for new, old in zip(good_new, good_old):
            a, b = new.ravel()
            c, d = old.ravel()
            a, b, c, d = int(a), int(b), int(c), int(d)
            
            # 计算运动幅度
            magnitude = np.sqrt((a-c)**2 + (b-d)**2)
            
            # 根据幅度选择颜色
            if magnitude > 2:
                color = (0, 255, 0)
                thickness = 2
            else:
                color = (200, 200, 200)
                thickness = 1
            
            cv2.arrowedLine(flow_vis_sparse, (c, d), (a, b), color, thickness, tipLength=0.3)
            cv2.circle(flow_vis_sparse, (a, b), 3, (0, 0, 255), -1)
    
    # 统计
    num_points_sparse = len(p0)
    num_tracked_sparse = len(good_new) if p1 is not None else 0
    flow_vectors = good_new - good_old if p1 is not None else np.array([])
    avg_magnitude_sparse = np.mean(np.linalg.norm(flow_vectors, axis=1)) if len(flow_vectors) > 0 else 0
    
    print(f"  - Time: {time_sparse*1000:.1f} ms")
    print(f"  - Feature points: {num_points_sparse}")
    print(f"  - Successfully tracked: {num_tracked_sparse}")
    print(f"  - Average magnitude: {avg_magnitude_sparse:.2f} px")
    
    # 对比分析
    print("\n" + "="*70)
    print("Comparison Summary:")
    print("="*70)
    print(f"\nComputation Time:")
    print(f"  - Dense:  {time_dense*1000:.1f} ms")
    print(f"  - Sparse: {time_sparse*1000:.1f} ms")
    print(f"  - Speedup: {time_dense/time_sparse:.1f}x faster")
    
    print(f"\nData Points:")
    print(f"  - Dense:  {num_pixels_dense} pixels")
    print(f"  - Sparse: {num_tracked_sparse} points")
    print(f"  - Reduction: {num_pixels_dense/max(num_tracked_sparse, 1):.0f}x fewer")
    
    print(f"\nMemory Usage (estimated):")
    memory_dense = num_pixels_dense * 2 * 4  # 2 channels, 4 bytes per float
    memory_sparse = num_tracked_sparse * 2 * 4
    print(f"  - Dense:  {memory_dense/1024:.1f} KB")
    print(f"  - Sparse: {memory_sparse/1024:.1f} KB")
    print(f"  - Reduction: {memory_dense/max(memory_sparse, 1):.0f}x less")
    
    # 可视化对比
    fig = plt.figure(figsize=(18, 10))
    
    # 原始帧
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB))
    plt.title('Frame t')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB))
    plt.title('Frame t+1')
    plt.axis('off')
    
    # 特征点检测
    feature_vis = cv2.cvtColor(gray1, cv2.COLOR_GRAY2BGR)
    for pt in p0:
        x, y = pt.ravel()
        cv2.circle(feature_vis, (int(x), int(y)), 3, (0, 255, 0), -1)
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(feature_vis, cv2.COLOR_BGR2RGB))
    plt.title(f'Feature Points\n({num_points_sparse} points)')
    plt.axis('off')
    
    # 稠密光流
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(flow_vis_dense, cv2.COLOR_BGR2RGB))
    plt.title(f'Dense Optical Flow\nTime: {time_dense*1000:.1f}ms\n'
             f'{num_pixels_dense} pixels')
    plt.axis('off')
    
    # 稀疏光流
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(flow_vis_sparse, cv2.COLOR_BGR2RGB))
    plt.title(f'Sparse Optical Flow\nTime: {time_sparse*1000:.1f}ms\n'
             f'{num_tracked_sparse} points')
    plt.axis('off')
    
    # 性能对比
    plt.subplot(2, 3, 6)
    categories = ['Time\n(ms)', 'Data Points\n(log scale)', 'Memory\n(KB)']
    dense_values = [time_dense*1000, np.log10(num_pixels_dense), memory_dense/1024]
    sparse_values = [time_sparse*1000, np.log10(max(num_tracked_sparse, 1)), memory_sparse/1024]
    
    x = np.arange(len(categories))
    width = 0.35
    
    plt.bar(x - width/2, dense_values, width, label='Dense', color='blue', alpha=0.7)
    plt.bar(x + width/2, sparse_values, width, label='Sparse', color='green', alpha=0.7)
    
    plt.xlabel('Metrics')
    plt.ylabel('Value')
    plt.title('Performance Comparison')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('dense_vs_sparse_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nResult saved as '光流跟踪教程/dense_vs_sparse_comparison.png'")


def realtime_camera_sparse():
    """
    实时摄像头稀疏光流演示
    """
    print("\n" + "="*70)
    print("Real-time Camera Sparse Optical Flow Demo")
    print("="*70)
    
    print("\nOpening camera...")
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 'r' to reset tracking")
    print("  - Press 'c' to clear trajectories")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Cannot open camera")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # 读取第一帧
    ret, old_frame = cap.read()
    if not ret:
        print("ERROR: Cannot read from camera")
        cap.release()
        return
    
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    
    # 参数
    feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
    lk_params = dict(winSize=(15, 15), maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    
    # 检测初始特征点
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
    
    # 创建随机颜色
    color = np.random.randint(0, 255, (100, 3))
    
    # 创建轨迹图像
    mask = np.zeros_like(old_frame)
    
    print("\nCamera opened successfully!")
    print("Tracking feature points...\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 计算光流
        if p0 is not None and len(p0) > 0:
            p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
            
            if p1 is not None:
                # 选择好的点
                good_new = p1[st == 1]
                good_old = p0[st == 1]
                
                # 绘制轨迹
                for i, (new, old) in enumerate(zip(good_new, good_old)):
                    a, b = new.ravel()
                    c, d = old.ravel()
                    a, b, c, d = int(a), int(b), int(c), int(d)
                    
                    mask = cv2.line(mask, (a, b), (c, d), color[i].tolist(), 2)
                    frame = cv2.circle(frame, (a, b), 5, color[i].tolist(), -1)
                
                # 更新
                p0 = good_new.reshape(-1, 1, 2)
        
        vis = cv2.add(frame, mask)
        
        # 添加信息
        num_points = len(p0) if p0 is not None else 0
        cv2.putText(vis, f'Tracking {num_points} points', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, "Press 'r' to reset, 'c' to clear, 'q' to quit", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Sparse Optical Flow', vis)
        
        old_gray = frame_gray.copy()
        frame_count += 1
        
        # 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            # 重新检测特征点
            p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **feature_params)
            mask = np.zeros_like(frame)
            print("Reset tracking")
        elif key == ord('c'):
            # 清除轨迹
            mask = np.zeros_like(frame)
            print("Clear trajectories")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nProcessed {frame_count} frames")
    print("Camera closed")


def main():
    """
    主函数
    """
    print("\n" + "="*70)
    print("Sparse Optical Flow Tutorial")
    print("="*70)
    print("\nThis tutorial demonstrates:")
    print("  1. Lucas-Kanade sparse optical flow")
    print("  2. Object tracking application")
    print("  3. Dense vs Sparse comparison")
    print("  4. Real-time camera demo")
    
    while True:
        print("\n" + "="*70)
        print("Select Demo:")
        print("="*70)
        print("  1. Lucas-Kanade Basic Demo")
        print("  2. Object Tracking Demo")
        print("  3. Dense vs Sparse Comparison")
        print("  4. Real-time Camera Demo")
        print("  5. Run All Demos (except camera)")
        print("  0. Exit")
        
        choice = input("\nEnter your choice (0-5): ").strip()
        
        if choice == '1':
            lucas_kanade_basic()
        elif choice == '2':
            object_tracking_demo()
        elif choice == '3':
            compare_dense_vs_sparse()
        elif choice == '4':
            realtime_camera_sparse()
        elif choice == '5':
            print("\nRunning all demos...")
            lucas_kanade_basic()
            object_tracking_demo()
            compare_dense_vs_sparse()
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
