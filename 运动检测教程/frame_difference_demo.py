"""
差值法检测移动物体教学Demo
==========================

应用场景：
    差值法是最简单的运动检测方法，通过比较连续帧之间的差异来检测运动
    适用于固定摄像头、背景相对静止的场景
    
数据流分析：
    视频流 → 帧提取 → 帧间差分 → 二值化 → 形态学处理 → 轮廓检测 → 运动物体标记

核心技术：
    1. 相邻帧差分法 (Adjacent Frame Difference)
    2. 三帧差分法 (Three Frame Difference)
    3. 背景差分法 (Background Subtraction)
    
优缺点：
    优点：计算简单、实时性好、对光照变化不敏感
    缺点：对慢速运动不敏感、可能产生空洞、受噪声影响

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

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


def create_synthetic_video():
    """
    创建合成视频用于演示
    包含移动的物体
    """
    print("\n" + "="*70)
    print("创建合成视频")
    print("="*70)
    
    frames = []
    num_frames = 30
    
    for i in range(num_frames):
        # 创建背景
        frame = np.ones((400, 600, 3), dtype=np.uint8) * 200
        
        # 添加静态背景元素
        cv2.rectangle(frame, (50, 50), (150, 150), (100, 100, 100), -1)
        cv2.circle(frame, (500, 100), 40, (150, 150, 150), -1)
        
        # 移动物体1：从左到右
        x1 = 50 + i * 15
        cv2.circle(frame, (x1, 250), 30, (0, 0, 255), -1)
        
        # 移动物体2：从上到下
        y2 = 50 + i * 10
        cv2.rectangle(frame, (300, y2), (350, y2+40), (0, 255, 0), -1)
        
        # 移动物体3：对角线移动
        x3 = 100 + i * 12
        y3 = 300 + i * 3
        cv2.ellipse(frame, (x3, y3), (25, 15), 0, 0, 360, (255, 0, 0), -1)
        
        frames.append(frame)
    
    print(f"  - 生成{len(frames)}帧图像")
    print(f"  - 图像大小: {frames[0].shape}")
    
    return frames


def adjacent_frame_difference(frames):
    """
    相邻帧差分法
    最简单的运动检测方法
    """
    print("\n" + "="*70)
    print("方法1: 相邻帧差分法")
    print("="*70)
    
    print("\n原理:")
    print("  D(t) = |Frame(t) - Frame(t-1)|")
    print("  比较相邻两帧的差异")
    
    # 选择几帧进行演示
    frame_indices = [10, 11, 12]
    
    results = []
    for i in range(len(frame_indices) - 1):
        idx1 = frame_indices[i]
        idx2 = frame_indices[i + 1]
        
        frame1 = cv2.cvtColor(frames[idx1], cv2.COLOR_BGR2GRAY)
        frame2 = cv2.cvtColor(frames[idx2], cv2.COLOR_BGR2GRAY)
        
        # 计算差分
        diff = cv2.absdiff(frame1, frame2)
        
        # 二值化
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        
        # 形态学处理去噪
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 标记运动区域
        result = frames[idx2].copy()
        motion_count = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:  # 过滤小区域
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
                motion_count += 1
        
        results.append({
            'frame1': frames[idx1],
            'frame2': frames[idx2],
            'diff': diff,
            'thresh': thresh,
            'result': result,
            'motion_count': motion_count
        })
        
        print(f"\n  帧{idx1}→{idx2}:")
        print(f"    - 检测到{motion_count}个运动区域")
    
    # 可视化
    fig = plt.figure(figsize=(18, 10))
    
    for i, res in enumerate(results):
        # 第一帧
        plt.subplot(3, 5, i*5 + 1)
        plt.imshow(cv2.cvtColor(res['frame1'], cv2.COLOR_BGR2RGB))
        plt.title(f'帧 t={frame_indices[i]}')
        plt.axis('off')
        
        # 第二帧
        plt.subplot(3, 5, i*5 + 2)
        plt.imshow(cv2.cvtColor(res['frame2'], cv2.COLOR_BGR2RGB))
        plt.title(f'帧 t={frame_indices[i+1]}')
        plt.axis('off')
        
        # 差分图
        plt.subplot(3, 5, i*5 + 3)
        plt.imshow(res['diff'], cmap='gray')
        plt.title('差分图')
        plt.axis('off')
        
        # 二值化
        plt.subplot(3, 5, i*5 + 4)
        plt.imshow(res['thresh'], cmap='gray')
        plt.title('二值化')
        plt.axis('off')
        
        # 检测结果
        plt.subplot(3, 5, i*5 + 5)
        plt.imshow(cv2.cvtColor(res['result'], cv2.COLOR_BGR2RGB))
        plt.title(f'检测结果\n{res["motion_count"]}个运动区域')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('adjacent_frame_difference.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'adjacent_frame_difference.png'")


def three_frame_difference(frames):
    """
    三帧差分法
    更鲁棒的运动检测方法
    """
    print("\n" + "="*70)
    print("方法2: 三帧差分法")
    print("="*70)
    
    print("\n原理:")
    print("  D1(t) = |Frame(t) - Frame(t-1)|")
    print("  D2(t) = |Frame(t+1) - Frame(t)|")
    print("  Motion = D1(t) AND D2(t)")
    print("  结合两次差分的结果，减少误检")
    
    # 选择三帧进行演示
    idx = 15
    frame1 = cv2.cvtColor(frames[idx-1], cv2.COLOR_BGR2GRAY)
    frame2 = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
    frame3 = cv2.cvtColor(frames[idx+1], cv2.COLOR_BGR2GRAY)
    
    # 第一次差分
    diff1 = cv2.absdiff(frame2, frame1)
    _, thresh1 = cv2.threshold(diff1, 30, 255, cv2.THRESH_BINARY)
    
    # 第二次差分
    diff2 = cv2.absdiff(frame3, frame2)
    _, thresh2 = cv2.threshold(diff2, 30, 255, cv2.THRESH_BINARY)
    
    # 逻辑与运算
    motion = cv2.bitwise_and(thresh1, thresh2)
    
    # 形态学处理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, kernel)
    motion = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, kernel)
    
    # 查找轮廓
    contours, _ = cv2.findContours(motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 标记运动区域
    result = frames[idx].copy()
    motion_count = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(result, f'Area:{int(area)}', (x, y-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            motion_count += 1
    
    print(f"\n  检测到{motion_count}个运动区域")
    
    # 可视化
    fig = plt.figure(figsize=(18, 10))
    
    plt.subplot(2, 4, 1)
    plt.imshow(frames[idx-1], cmap='gray')
    plt.title(f'帧 t-1 (#{idx-1})')
    plt.axis('off')
    
    plt.subplot(2, 4, 2)
    plt.imshow(frames[idx], cmap='gray')
    plt.title(f'帧 t (#{idx})')
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(frames[idx+1], cmap='gray')
    plt.title(f'帧 t+1 (#{idx+1})')
    plt.axis('off')
    
    plt.subplot(2, 4, 4)
    # 三帧叠加显示
    overlay = cv2.addWeighted(frames[idx-1], 0.33, frames[idx], 0.33, 0)
    overlay = cv2.addWeighted(overlay, 1.0, frames[idx+1], 0.33, 0)
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title('三帧叠加')
    plt.axis('off')
    
    plt.subplot(2, 4, 5)
    plt.imshow(diff1, cmap='gray')
    plt.title('差分1: |t - (t-1)|')
    plt.axis('off')
    
    plt.subplot(2, 4, 6)
    plt.imshow(diff2, cmap='gray')
    plt.title('差分2: |(t+1) - t|')
    plt.axis('off')
    
    plt.subplot(2, 4, 7)
    plt.imshow(motion, cmap='gray')
    plt.title('逻辑与结果\n(运动区域)')
    plt.axis('off')
    
    plt.subplot(2, 4, 8)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f'检测结果\n{motion_count}个运动区域')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('three_frame_difference.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'three_frame_difference.png'")


def background_subtraction(frames):
    """
    背景差分法
    使用背景模型进行运动检测
    """
    print("\n" + "="*70)
    print("方法3: 背景差分法")
    print("="*70)
    
    print("\n原理:")
    print("  1. 建立背景模型（通常使用初始帧或平均帧）")
    print("  2. 当前帧与背景模型做差分")
    print("  3. 差异大的区域即为运动物体")
    
    # 方法1: 使用第一帧作为背景
    print("\n方法1: 静态背景（第一帧）")
    background = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    
    # 选择一帧进行检测
    idx = 20
    current_frame = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
    
    # 背景差分
    diff = cv2.absdiff(current_frame, background)
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    
    # 形态学处理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # 查找轮廓
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    result1 = frames[idx].copy()
    motion_count1 = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result1, (x, y), (x+w, y+h), (0, 255, 0), 2)
            motion_count1 += 1
    
    print(f"  - 检测到{motion_count1}个运动区域")
    
    # 方法2: 使用平均背景
    print("\n方法2: 平均背景（前5帧平均）")
    avg_background = np.zeros_like(frames[0], dtype=np.float32)
    for i in range(5):
        avg_background += frames[i].astype(np.float32)
    avg_background = (avg_background / 5).astype(np.uint8)
    avg_background_gray = cv2.cvtColor(avg_background, cv2.COLOR_BGR2GRAY)
    
    # 背景差分
    diff2 = cv2.absdiff(current_frame, avg_background_gray)
    _, thresh2 = cv2.threshold(diff2, 30, 255, cv2.THRESH_BINARY)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_OPEN, kernel)
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)
    
    # 查找轮廓
    contours2, _ = cv2.findContours(thresh2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    result2 = frames[idx].copy()
    motion_count2 = 0
    for contour in contours2:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result2, (x, y), (x+w, y+h), (255, 0, 0), 2)
            motion_count2 += 1
    
    print(f"  - 检测到{motion_count2}个运动区域")
    
    # 方法3: 使用OpenCV的背景减除器
    print("\n方法3: MOG2背景减除器（自适应背景）")
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=5,
        varThreshold=16,
        detectShadows=True
    )
    
    # 训练背景模型
    for i in range(10):
        bg_subtractor.apply(frames[i])
    
    # 应用到当前帧
    fg_mask = bg_subtractor.apply(frames[idx])
    
    # 去除阴影（阴影值为127）
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    
    # 形态学处理
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    
    # 查找轮廓
    contours3, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    result3 = frames[idx].copy()
    motion_count3 = 0
    for contour in contours3:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result3, (x, y), (x+w, y+h), (0, 0, 255), 2)
            motion_count3 += 1
    
    print(f"  - 检测到{motion_count3}个运动区域")
    
    # 可视化
    fig = plt.figure(figsize=(18, 10))
    
    plt.subplot(3, 4, 1)
    plt.imshow(cv2.cvtColor(frames[0], cv2.COLOR_BGR2RGB))
    plt.title('背景帧\n(第1帧)')
    plt.axis('off')
    
    plt.subplot(3, 4, 2)
    plt.imshow(cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB))
    plt.title(f'当前帧\n(第{idx}帧)')
    plt.axis('off')
    
    plt.subplot(3, 4, 3)
    plt.imshow(diff, cmap='gray')
    plt.title('背景差分\n(静态背景)')
    plt.axis('off')
    
    plt.subplot(3, 4, 4)
    plt.imshow(cv2.cvtColor(result1, cv2.COLOR_BGR2RGB))
    plt.title(f'检测结果1\n{motion_count1}个区域')
    plt.axis('off')
    
    plt.subplot(3, 4, 5)
    plt.imshow(cv2.cvtColor(avg_background, cv2.COLOR_BGR2RGB))
    plt.title('平均背景\n(前5帧)')
    plt.axis('off')
    
    plt.subplot(3, 4, 6)
    plt.imshow(cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB))
    plt.title(f'当前帧\n(第{idx}帧)')
    plt.axis('off')
    
    plt.subplot(3, 4, 7)
    plt.imshow(diff2, cmap='gray')
    plt.title('背景差分\n(平均背景)')
    plt.axis('off')
    
    plt.subplot(3, 4, 8)
    plt.imshow(cv2.cvtColor(result2, cv2.COLOR_BGR2RGB))
    plt.title(f'检测结果2\n{motion_count2}个区域')
    plt.axis('off')
    
    plt.subplot(3, 4, 9)
    # 显示背景模型
    bg_model = bg_subtractor.getBackgroundImage()
    plt.imshow(cv2.cvtColor(bg_model, cv2.COLOR_BGR2RGB))
    plt.title('MOG2背景模型\n(自适应)')
    plt.axis('off')
    
    plt.subplot(3, 4, 10)
    plt.imshow(cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB))
    plt.title(f'当前帧\n(第{idx}帧)')
    plt.axis('off')
    
    plt.subplot(3, 4, 11)
    plt.imshow(fg_mask, cmap='gray')
    plt.title('前景掩码\n(MOG2)')
    plt.axis('off')
    
    plt.subplot(3, 4, 12)
    plt.imshow(cv2.cvtColor(result3, cv2.COLOR_BGR2RGB))
    plt.title(f'检测结果3\n{motion_count3}个区域')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('background_subtraction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'background_subtraction.png'")


def motion_tracking(frames):
    """
    运动跟踪
    检测并跟踪运动物体的轨迹
    """
    print("\n" + "="*70)
    print("应用: 运动跟踪")
    print("="*70)
    
    print("\n步骤:")
    print("  1. 使用背景差分检测运动物体")
    print("  2. 计算运动物体的质心")
    print("  3. 记录轨迹")
    
    # 使用MOG2背景减除器
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=5,
        varThreshold=16,
        detectShadows=False
    )
    
    # 训练背景
    for i in range(5):
        bg_subtractor.apply(frames[i])
    
    # 跟踪轨迹
    trajectories = {}  # {object_id: [(x, y), ...]}
    next_id = 0
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    # 处理每一帧
    tracking_results = []
    for idx in range(5, len(frames)):
        frame = frames[idx]
        
        # 背景差分
        fg_mask = bg_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 当前帧的质心
        current_centroids = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:
                M = cv2.moments(contour)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    current_centroids.append((cx, cy))
        
        # 简单的最近邻匹配
        matched = set()
        for centroid in current_centroids:
            min_dist = float('inf')
            best_id = None
            
            # 查找最近的已有轨迹
            for obj_id, trajectory in trajectories.items():
                if len(trajectory) > 0:
                    last_pos = trajectory[-1]
                    dist = np.sqrt((centroid[0] - last_pos[0])**2 + 
                                 (centroid[1] - last_pos[1])**2)
                    if dist < min_dist and dist < 50:  # 距离阈值
                        min_dist = dist
                        best_id = obj_id
            
            if best_id is not None:
                trajectories[best_id].append(centroid)
                matched.add(best_id)
            else:
                # 新物体
                trajectories[next_id] = [centroid]
                next_id += 1
        
        # 保存结果用于可视化
        if idx % 5 == 0:  # 每5帧保存一次
            result = frame.copy()
            
            # 绘制轨迹
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), 
                     (255, 255, 0), (255, 0, 255), (0, 255, 255)]
            
            for obj_id, trajectory in trajectories.items():
                if len(trajectory) > 1:
                    color = colors[obj_id % len(colors)]
                    
                    # 绘制轨迹线
                    for i in range(1, len(trajectory)):
                        cv2.line(result, trajectory[i-1], trajectory[i], color, 2)
                    
                    # 绘制当前位置
                    if len(trajectory) > 0:
                        cv2.circle(result, trajectory[-1], 8, color, -1)
                        cv2.putText(result, f'ID:{obj_id}', 
                                  (trajectory[-1][0]+10, trajectory[-1][1]),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            tracking_results.append({
                'frame': result,
                'frame_idx': idx,
                'num_objects': len([t for t in trajectories.values() if len(t) > 0])
            })
    
    print(f"\n  - 跟踪了{len(trajectories)}个物体")
    for obj_id, trajectory in trajectories.items():
        print(f"    物体{obj_id}: {len(trajectory)}个位置点")
    
    # 可视化
    fig = plt.figure(figsize=(18, 12))
    
    for i, res in enumerate(tracking_results[:6]):
        plt.subplot(2, 3, i+1)
        plt.imshow(cv2.cvtColor(res['frame'], cv2.COLOR_BGR2RGB))
        plt.title(f'帧 {res["frame_idx"]}\n跟踪{res["num_objects"]}个物体')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('motion_tracking.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'motion_tracking.png'")


def comparison_methods(frames):
    """
    对比不同方法的效果
    """
    print("\n" + "="*70)
    print("方法对比")
    print("="*70)
    
    idx = 15
    frame_prev = cv2.cvtColor(frames[idx-1], cv2.COLOR_BGR2GRAY)
    frame_curr = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
    frame_next = cv2.cvtColor(frames[idx+1], cv2.COLOR_BGR2GRAY)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    # 方法1: 相邻帧差分
    diff_adj = cv2.absdiff(frame_curr, frame_prev)
    _, thresh_adj = cv2.threshold(diff_adj, 30, 255, cv2.THRESH_BINARY)
    thresh_adj = cv2.morphologyEx(thresh_adj, cv2.MORPH_OPEN, kernel)
    contours_adj, _ = cv2.findContours(thresh_adj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    count_adj = sum(1 for c in contours_adj if cv2.contourArea(c) > 100)
    
    # 方法2: 三帧差分
    diff1 = cv2.absdiff(frame_curr, frame_prev)
    diff2 = cv2.absdiff(frame_next, frame_curr)
    _, thresh1 = cv2.threshold(diff1, 30, 255, cv2.THRESH_BINARY)
    _, thresh2 = cv2.threshold(diff2, 30, 255, cv2.THRESH_BINARY)
    thresh_three = cv2.bitwise_and(thresh1, thresh2)
    thresh_three = cv2.morphologyEx(thresh_three, cv2.MORPH_OPEN, kernel)
    contours_three, _ = cv2.findContours(thresh_three, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    count_three = sum(1 for c in contours_three if cv2.contourArea(c) > 100)
    
    # 方法3: 背景差分
    background = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    diff_bg = cv2.absdiff(frame_curr, background)
    _, thresh_bg = cv2.threshold(diff_bg, 30, 255, cv2.THRESH_BINARY)
    thresh_bg = cv2.morphologyEx(thresh_bg, cv2.MORPH_OPEN, kernel)
    contours_bg, _ = cv2.findContours(thresh_bg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    count_bg = sum(1 for c in contours_bg if cv2.contourArea(c) > 100)
    
    print("\n检测结果对比:")
    print(f"  相邻帧差分: {count_adj}个运动区域")
    print(f"  三帧差分: {count_three}个运动区域")
    print(f"  背景差分: {count_bg}个运动区域")
    
    # 可视化
    fig = plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB))
    plt.title('当前帧')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(thresh_adj, cmap='gray')
    plt.title(f'相邻帧差分\n{count_adj}个区域')
    plt.axis('off')
    
    result_adj = frames[idx].copy()
    for c in contours_adj:
        if cv2.contourArea(c) > 100:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(result_adj, (x, y), (x+w, y+h), (0, 255, 0), 2)
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(result_adj, cv2.COLOR_BGR2RGB))
    plt.title('检测结果')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(thresh_three, cmap='gray')
    plt.title(f'三帧差分\n{count_three}个区域')
    plt.axis('off')
    
    result_three = frames[idx].copy()
    for c in contours_three:
        if cv2.contourArea(c) > 100:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(result_three, (x, y), (x+w, y+h), (255, 0, 0), 2)
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(result_three, cv2.COLOR_BGR2RGB))
    plt.title('检测结果')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    # 方法对比表格
    methods = ['相邻帧差分', '三帧差分', '背景差分']
    counts = [count_adj, count_three, count_bg]
    colors_bar = ['green', 'blue', 'red']
    
    plt.bar(methods, counts, color=colors_bar, alpha=0.7)
    plt.ylabel('检测到的运动区域数')
    plt.title('方法对比')
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('method_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'method_comparison.png'")


def main():
    """
    主函数：运行所有示例
    """
    print("=" * 70)
    print("差值法检测移动物体教学Demo")
    print("=" * 70)
    print("\n差值法是最基础的运动检测方法")
    print("主要方法:")
    print("  1. 相邻帧差分法 - 最简单")
    print("  2. 三帧差分法 - 更鲁棒")
    print("  3. 背景差分法 - 最常用")
    
    # 创建合成视频
    frames = create_synthetic_video()
    
    # 1. 相邻帧差分
    adjacent_frame_difference(frames)
    
    # 2. 三帧差分
    three_frame_difference(frames)
    
    # 3. 背景差分
    background_subtraction(frames)
    
    # 4. 运动跟踪
    motion_tracking(frames)
    
    # 5. 方法对比
    comparison_methods(frames)
    
    print("\n" + "=" * 70)
    print("Demo运行完成！所有结果图已保存。")
    print("=" * 70)
    print("\n关键要点:")
    print("  1. 相邻帧差分简单但可能有空洞")
    print("  2. 三帧差分更鲁棒，减少误检")
    print("  3. 背景差分适合固定摄像头场景")
    print("  4. 形态学处理可以改善检测效果")
    print("  5. 结合轮廓分析可以跟踪物体")


if __name__ == "__main__":
    main()
