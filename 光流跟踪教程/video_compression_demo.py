"""
视频压缩中的运动补偿预测演示
=====================================

本演示展示光流法在视频压缩中的应用原理：
1. 运动估计（Motion Estimation）
2. 运动补偿（Motion Compensation）
3. 残差计算与压缩
4. 帧重建

模拟 H.264/H.265 编码器的基本流程

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 设置中文显示
import platform
system = platform.system()
if system == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC']
elif system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False


def create_moving_scene():
    """
    创建一个简单的运动场景用于演示
    """
    frames = []
    num_frames = 10
    
    for i in range(num_frames):
        # 创建背景
        frame = np.ones((240, 320, 3), dtype=np.uint8) * 200
        
        # 添加静态背景纹理
        for y in range(0, 240, 20):
            cv2.line(frame, (0, y), (320, y), (180, 180, 180), 1)
        for x in range(0, 320, 20):
            cv2.line(frame, (x, 0), (x, 240), (180, 180, 180), 1)
        
        # 运动物体：从左向右移动的圆
        x_pos = 50 + i * 25
        cv2.circle(frame, (x_pos, 120), 30, (0, 0, 255), -1)
        
        # 添加文字
        cv2.putText(frame, f'Frame {i}', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        frames.append(frame)
    
    return frames


def block_matching_motion_estimation(ref_frame, cur_frame, block_size=16, search_range=16):
    """
    块匹配运动估计算法
    
    参数:
        ref_frame: 参考帧（灰度图）
        cur_frame: 当前帧（灰度图）
        block_size: 宏块大小
        search_range: 搜索范围
    
    返回:
        motion_vectors: 运动向量场
        predicted_frame: 预测帧
    """
    h, w = ref_frame.shape
    motion_vectors = np.zeros((h // block_size, w // block_size, 2))
    predicted_frame = np.zeros_like(ref_frame)
    
    # 遍历每个宏块
    for by in range(0, h - block_size + 1, block_size):
        for bx in range(0, w - block_size + 1, block_size):
            # 当前块
            current_block = cur_frame[by:by+block_size, bx:bx+block_size]
            
            min_sad = float('inf')
            best_dx, best_dy = 0, 0
            
            # 在搜索窗口中寻找最佳匹配
            for dy in range(-search_range, search_range + 1):
                for dx in range(-search_range, search_range + 1):
                    # 计算参考块的位置
                    ref_y = by + dy
                    ref_x = bx + dx
                    
                    # 边界检查
                    if (ref_y < 0 or ref_y + block_size > h or
                        ref_x < 0 or ref_x + block_size > w):
                        continue
                    
                    # 参考块
                    ref_block = ref_frame[ref_y:ref_y+block_size, 
                                         ref_x:ref_x+block_size]
                    
                    # 计算 SAD (Sum of Absolute Differences)
                    sad = np.sum(np.abs(current_block.astype(int) - 
                                       ref_block.astype(int)))
                    
                    if sad < min_sad:
                        min_sad = sad
                        best_dx, best_dy = dx, dy
            
            # 保存运动向量
            block_idx_y = by // block_size
            block_idx_x = bx // block_size
            motion_vectors[block_idx_y, block_idx_x] = [best_dx, best_dy]
            
            # 使用运动向量预测当前块
            pred_y = by + best_dy
            pred_x = bx + best_dx
            
            if (pred_y >= 0 and pred_y + block_size <= h and
                pred_x >= 0 and pred_x + block_size <= w):
                predicted_frame[by:by+block_size, bx:bx+block_size] = \
                    ref_frame[pred_y:pred_y+block_size, pred_x:pred_x+block_size]
    
    return motion_vectors, predicted_frame


def optical_flow_motion_estimation(ref_frame, cur_frame):
    """
    使用光流法进行运动估计
    """
    flow = cv2.calcOpticalFlowFarneback(
        ref_frame, cur_frame, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    
    # 使用光流预测当前帧
    h, w = ref_frame.shape
    flow_map = np.zeros((h, w, 2), dtype=np.float32)
    flow_map[:, :, 0] = np.arange(w)
    flow_map[:, :, 1] = np.arange(h)[:, np.newaxis]
    flow_map = flow_map + flow
    
    predicted_frame = cv2.remap(ref_frame, flow_map, None, cv2.INTER_LINEAR)
    
    return flow, predicted_frame



def calculate_compression_metrics(original, predicted, residual):
    """
    计算压缩相关指标
    """
    # PSNR (Peak Signal-to-Noise Ratio)
    mse = np.mean((original.astype(float) - predicted.astype(float)) ** 2)
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    
    # 压缩率估算
    # 原始帧大小
    original_size = original.size
    
    # 预测帧大小 = 运动向量 + 残差
    # 假设运动向量用2字节/块，残差用1字节/像素（量化后）
    residual_nonzero = np.count_nonzero(residual)
    compressed_size = residual_nonzero  # 简化估算
    
    compression_ratio = original_size / max(compressed_size, 1)
    
    return psnr, compression_ratio


def visualize_motion_vectors(frame, motion_vectors, block_size=16):
    """
    可视化运动向量
    """
    vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    h, w = frame.shape
    
    for by in range(motion_vectors.shape[0]):
        for bx in range(motion_vectors.shape[1]):
            dx, dy = motion_vectors[by, bx]
            
            # 块中心点
            center_y = by * block_size + block_size // 2
            center_x = bx * block_size + block_size // 2
            
            # 绘制运动向量
            if abs(dx) > 0.5 or abs(dy) > 0.5:
                pt1 = (center_x, center_y)
                pt2 = (int(center_x + dx * 2), int(center_y + dy * 2))
                cv2.arrowedLine(vis, pt1, pt2, (0, 255, 0), 2, tipLength=0.3)
    
    return vis


def demo_block_matching():
    """
    演示块匹配运动估计
    """
    print("\n" + "="*70)
    print("Block Matching Motion Estimation Demo")
    print("="*70)
    
    # 创建测试视频
    frames = create_moving_scene()
    
    # 选择两帧进行演示
    ref_idx, cur_idx = 3, 4
    ref_frame_color = frames[ref_idx]
    cur_frame_color = frames[cur_idx]
    
    # 转换为灰度图
    ref_frame = cv2.cvtColor(ref_frame_color, cv2.COLOR_BGR2GRAY)
    cur_frame = cv2.cvtColor(cur_frame_color, cv2.COLOR_BGR2GRAY)
    
    print(f"\nProcessing frames {ref_idx} -> {cur_idx}")
    print("Block size: 16x16")
    print("Search range: ±16 pixels")
    
    # 块匹配运动估计
    motion_vectors, predicted_frame = block_matching_motion_estimation(
        ref_frame, cur_frame, block_size=16, search_range=16
    )
    
    # 计算残差
    residual = cur_frame.astype(int) - predicted_frame.astype(int)
    residual_vis = np.clip(residual + 128, 0, 255).astype(np.uint8)
    
    # 重建帧
    reconstructed = predicted_frame.astype(int) + residual
    reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
    
    # 计算指标
    psnr, compression_ratio = calculate_compression_metrics(
        cur_frame, predicted_frame, residual
    )
    
    print(f"\nResults:")
    print(f"  - PSNR: {psnr:.2f} dB")
    print(f"  - Estimated compression ratio: {compression_ratio:.2f}x")
    print(f"  - Residual energy: {np.sum(np.abs(residual))}")
    
    # 可视化运动向量
    mv_vis = visualize_motion_vectors(ref_frame, motion_vectors, block_size=16)
    
    # 绘制结果
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 4, figure=fig)
    
    # 第一行
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(ref_frame_color, cv2.COLOR_BGR2RGB))
    ax1.set_title(f'Reference Frame (t={ref_idx})')
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(cur_frame_color, cv2.COLOR_BGR2RGB))
    ax2.set_title(f'Current Frame (t={cur_idx})')
    ax2.axis('off')
    
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(cv2.cvtColor(mv_vis, cv2.COLOR_BGR2RGB))
    ax3.set_title('Motion Vectors')
    ax3.axis('off')
    
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.imshow(predicted_frame, cmap='gray')
    ax4.set_title(f'Predicted Frame\nPSNR: {psnr:.1f}dB')
    ax4.axis('off')
    
    # 第二行
    ax5 = fig.add_subplot(gs[1, 0])
    ax5.imshow(residual_vis, cmap='gray')
    ax5.set_title('Residual (offset +128)')
    ax5.axis('off')
    
    ax6 = fig.add_subplot(gs[1, 1])
    ax6.imshow(reconstructed, cmap='gray')
    ax6.set_title('Reconstructed Frame')
    ax6.axis('off')
    
    ax7 = fig.add_subplot(gs[1, 2])
    diff = np.abs(cur_frame.astype(int) - reconstructed.astype(int))
    ax7.imshow(diff, cmap='hot')
    ax7.set_title(f'Reconstruction Error\nMax: {np.max(diff)}')
    ax7.axis('off')
    
    ax8 = fig.add_subplot(gs[1, 3])
    # 显示残差直方图
    ax8.hist(residual.flatten(), bins=50, color='blue', alpha=0.7)
    ax8.set_title('Residual Distribution')
    ax8.set_xlabel('Residual Value')
    ax8.set_ylabel('Frequency')
    ax8.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('block_matching_compression.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nResult saved as '光流跟踪教程/block_matching_compression.png'")


def demo_optical_flow_compression():
    """
    演示光流法运动补偿
    """
    print("\n" + "="*70)
    print("Optical Flow Motion Compensation Demo")
    print("="*70)
    
    # 创建测试视频
    frames = create_moving_scene()
    
    # 选择两帧
    ref_idx, cur_idx = 3, 4
    ref_frame_color = frames[ref_idx]
    cur_frame_color = frames[cur_idx]
    
    ref_frame = cv2.cvtColor(ref_frame_color, cv2.COLOR_BGR2GRAY)
    cur_frame = cv2.cvtColor(cur_frame_color, cv2.COLOR_BGR2GRAY)
    
    print(f"\nProcessing frames {ref_idx} -> {cur_idx}")
    print("Using Farneback optical flow")
    
    # 光流运动估计
    flow, predicted_frame = optical_flow_motion_estimation(ref_frame, cur_frame)
    
    # 计算残差
    residual = cur_frame.astype(int) - predicted_frame.astype(int)
    residual_vis = np.clip(residual + 128, 0, 255).astype(np.uint8)
    
    # 重建
    reconstructed = predicted_frame.astype(int) + residual
    reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
    
    # 计算指标
    psnr, compression_ratio = calculate_compression_metrics(
        cur_frame, predicted_frame, residual
    )
    
    print(f"\nResults:")
    print(f"  - PSNR: {psnr:.2f} dB")
    print(f"  - Estimated compression ratio: {compression_ratio:.2f}x")
    
    # 可视化光流
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = angle * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    # 绘制结果
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 4, figure=fig)
    
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(ref_frame_color, cv2.COLOR_BGR2RGB))
    ax1.set_title(f'Reference Frame (t={ref_idx})')
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(cur_frame_color, cv2.COLOR_BGR2RGB))
    ax2.set_title(f'Current Frame (t={cur_idx})')
    ax2.axis('off')
    
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(cv2.cvtColor(flow_vis, cv2.COLOR_BGR2RGB))
    ax3.set_title('Optical Flow (HSV)')
    ax3.axis('off')
    
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.imshow(predicted_frame, cmap='gray')
    ax4.set_title(f'Predicted Frame\nPSNR: {psnr:.1f}dB')
    ax4.axis('off')
    
    ax5 = fig.add_subplot(gs[1, 0])
    ax5.imshow(residual_vis, cmap='gray')
    ax5.set_title('Residual (offset +128)')
    ax5.axis('off')
    
    ax6 = fig.add_subplot(gs[1, 1])
    ax6.imshow(reconstructed, cmap='gray')
    ax6.set_title('Reconstructed Frame')
    ax6.axis('off')
    
    ax7 = fig.add_subplot(gs[1, 2])
    diff = np.abs(cur_frame.astype(int) - reconstructed.astype(int))
    ax7.imshow(diff, cmap='hot')
    ax7.set_title(f'Reconstruction Error\nMax: {np.max(diff)}')
    ax7.axis('off')
    
    ax8 = fig.add_subplot(gs[1, 3])
    ax8.imshow(magnitude, cmap='jet')
    ax8.set_title('Flow Magnitude')
    ax8.axis('off')
    
    plt.tight_layout()
    plt.savefig('optical_flow_compression.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nResult saved as '光流跟踪教程/optical_flow_compression.png'")


def compare_compression_methods():
    """
    比较不同运动估计方法的压缩效果
    """
    print("\n" + "="*70)
    print("Compression Methods Comparison")
    print("="*70)
    
    frames = create_moving_scene()
    
    results = {
        'frame_pairs': [],
        'block_matching': {'psnr': [], 'ratio': []},
        'optical_flow': {'psnr': [], 'ratio': []},
        'no_prediction': {'psnr': [], 'ratio': []}
    }
    
    # 测试多个帧对
    for i in range(len(frames) - 1):
        ref_frame = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        cur_frame = cv2.cvtColor(frames[i+1], cv2.COLOR_BGR2GRAY)
        
        results['frame_pairs'].append(f'{i}->{i+1}')
        
        # 块匹配
        _, pred_bm = block_matching_motion_estimation(ref_frame, cur_frame)
        residual_bm = cur_frame.astype(int) - pred_bm.astype(int)
        psnr_bm, ratio_bm = calculate_compression_metrics(cur_frame, pred_bm, residual_bm)
        results['block_matching']['psnr'].append(psnr_bm)
        results['block_matching']['ratio'].append(ratio_bm)
        
        # 光流
        _, pred_of = optical_flow_motion_estimation(ref_frame, cur_frame)
        residual_of = cur_frame.astype(int) - pred_of.astype(int)
        psnr_of, ratio_of = calculate_compression_metrics(cur_frame, pred_of, residual_of)
        results['optical_flow']['psnr'].append(psnr_of)
        results['optical_flow']['ratio'].append(ratio_of)
        
        # 无预测（直接存储）
        pred_none = np.zeros_like(cur_frame)
        residual_none = cur_frame.astype(int) - pred_none.astype(int)
        psnr_none, ratio_none = calculate_compression_metrics(cur_frame, pred_none, residual_none)
        results['no_prediction']['psnr'].append(psnr_none)
        results['no_prediction']['ratio'].append(1.0)  # 无压缩
    
    # 可视化对比
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    x = range(len(results['frame_pairs']))
    
    # PSNR对比
    ax1.plot(x, results['block_matching']['psnr'], 'o-', label='Block Matching', linewidth=2)
    ax1.plot(x, results['optical_flow']['psnr'], 's-', label='Optical Flow', linewidth=2)
    ax1.set_xlabel('Frame Pair')
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('Prediction Quality Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(results['frame_pairs'], rotation=45)
    
    # 压缩率对比
    ax2.plot(x, results['block_matching']['ratio'], 'o-', label='Block Matching', linewidth=2)
    ax2.plot(x, results['optical_flow']['ratio'], 's-', label='Optical Flow', linewidth=2)
    ax2.axhline(y=1.0, color='r', linestyle='--', label='No Prediction', linewidth=2)
    ax2.set_xlabel('Frame Pair')
    ax2.set_ylabel('Compression Ratio')
    ax2.set_title('Compression Efficiency Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(results['frame_pairs'], rotation=45)
    
    plt.tight_layout()
    plt.savefig('compression_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 打印统计
    print("\nAverage Results:")
    print(f"Block Matching:")
    print(f"  - Avg PSNR: {np.mean(results['block_matching']['psnr']):.2f} dB")
    print(f"  - Avg Compression Ratio: {np.mean(results['block_matching']['ratio']):.2f}x")
    print(f"Optical Flow:")
    print(f"  - Avg PSNR: {np.mean(results['optical_flow']['psnr']):.2f} dB")
    print(f"  - Avg Compression Ratio: {np.mean(results['optical_flow']['ratio']):.2f}x")
    
    print("\nResult saved as '光流跟踪教程/compression_comparison.png'")


def main():
    """
    主函数
    """
    print("\n" + "="*70)
    print("Video Compression with Motion Compensation")
    print("="*70)
    print("\nThis demo shows how optical flow is used in video compression:")
    print("  1. Block Matching Motion Estimation")
    print("  2. Optical Flow Motion Compensation")
    print("  3. Compression Methods Comparison")
    
    while True:
        print("\n" + "="*70)
        print("Select Demo:")
        print("="*70)
        print("  1. Block Matching Demo")
        print("  2. Optical Flow Compression Demo")
        print("  3. Compare Methods")
        print("  4. Run All Demos")
        print("  0. Exit")
        
        choice = input("\nEnter your choice (0-4): ").strip()
        
        if choice == '1':
            demo_block_matching()
        elif choice == '2':
            demo_optical_flow_compression()
        elif choice == '3':
            compare_compression_methods()
        elif choice == '4':
            print("\nRunning all demos...")
            demo_block_matching()
            demo_optical_flow_compression()
            compare_compression_methods()
            print("\n" + "="*70)
            print("All demos completed!")
            print("="*70)
        elif choice == '0':
            print("\nExiting. Goodbye!")
            break
        else:
            print("\nInvalid choice. Please try again.")


if __name__ == "__main__":
    main()
