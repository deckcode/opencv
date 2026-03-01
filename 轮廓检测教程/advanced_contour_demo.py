"""
轮廓检测高级应用Demo
====================

展示轮廓检测在实际场景中的高级应用：
1. 零件计数与分类
2. 缺陷检测
3. 文档扫描与矫正
4. 手势识别

作者：OpenCV教学示例
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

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


def parts_counting_classification():
    """
    应用1: 零件计数与分类
    根据形状和大小对零件进行分类统计
    """
    print("\n" + "="*70)
    print("应用1: 零件计数与分类")
    print("="*70)
    
    # 创建模拟零件图像
    img = np.zeros((500, 700), dtype=np.uint8)
    
    # 大螺母（六边形）
    for pos in [(100, 100), (250, 100), (400, 100)]:
        hexagon = np.array([
            [pos[0], pos[1]-40], [pos[0]+35, pos[1]-20],
            [pos[0]+35, pos[1]+20], [pos[0], pos[1]+40],
            [pos[0]-35, pos[1]+20], [pos[0]-35, pos[1]-20]
        ], np.int32)
        cv2.fillPoly(img, [hexagon], 255)
        cv2.circle(img, pos, 15, 0, -1)  # 中心孔
    
    # 小螺母
    for pos in [(550, 100), (620, 100)]:
        hexagon = np.array([
            [pos[0], pos[1]-25], [pos[0]+22, pos[1]-12],
            [pos[0]+22, pos[1]+12], [pos[0], pos[1]+25],
            [pos[0]-22, pos[1]+12], [pos[0]-22, pos[1]-12]
        ], np.int32)
        cv2.fillPoly(img, [hexagon], 255)
        cv2.circle(img, pos, 10, 0, -1)
    
    # 圆形垫片（大）
    for pos in [(100, 280), (250, 280)]:
        cv2.circle(img, pos, 50, 255, -1)
        cv2.circle(img, pos, 20, 0, -1)
    
    # 圆形垫片（小）
    for pos in [(400, 280), (550, 280), (620, 280)]:
        cv2.circle(img, pos, 30, 255, -1)
        cv2.circle(img, pos, 12, 0, -1)
    
    # 矩形零件
    for pos in [(100, 420), (250, 420), (400, 420), (550, 420)]:
        cv2.rectangle(img, (pos[0]-40, pos[1]-30), (pos[0]+40, pos[1]+30), 255, -1)
    
    print("\n步骤1: 查找轮廓")
    contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  - 检测到{len(contours)}个轮廓")
    
    print("\n步骤2: 分类零件")
    
    # 分类统计
    parts = {
        '大螺母': [],
        '小螺母': [],
        '大垫片': [],
        '小垫片': [],
        '矩形零件': []
    }
    
    # 只处理外轮廓
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] == -1:  # 外轮廓
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            if area < 500:  # 过滤太小的轮廓
                continue
            
            # 多边形逼近
            approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
            vertices = len(approx)
            
            # 圆形度
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            
            # 分类逻辑
            if vertices == 6:  # 六边形 - 螺母
                if area > 3000:
                    parts['大螺母'].append(contour)
                else:
                    parts['小螺母'].append(contour)
            elif circularity > 0.8:  # 圆形 - 垫片
                if area > 5000:
                    parts['大垫片'].append(contour)
                else:
                    parts['小垫片'].append(contour)
            elif vertices == 4:  # 矩形
                parts['矩形零件'].append(contour)
    
    print("\n分类结果:")
    total = 0
    for part_type, contours_list in parts.items():
        count = len(contours_list)
        total += count
        print(f"  {part_type}: {count}个")
    print(f"  总计: {total}个零件")
    
    # 可视化
    fig = plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像')
    plt.axis('off')
    
    plt.subplot(2, 2, 2)
    # 用不同颜色标记不同类型
    result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    colors = {
        '大螺母': (255, 0, 0),
        '小螺母': (255, 128, 0),
        '大垫片': (0, 255, 0),
        '小垫片': (0, 255, 128),
        '矩形零件': (0, 0, 255)
    }
    for part_type, contours_list in parts.items():
        for contour in contours_list:
            cv2.drawContours(result, [contour], -1, colors[part_type], 3)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title('分类结果')
    plt.axis('off')
    
    plt.subplot(2, 2, 3)
    # 统计图
    part_names = list(parts.keys())
    part_counts = [len(parts[name]) for name in part_names]
    plt.bar(range(len(part_names)), part_counts, color=['red', 'orange', 'green', 'lightgreen', 'blue'])
    plt.xticks(range(len(part_names)), part_names, rotation=15)
    plt.ylabel('数量')
    plt.title('零件统计')
    plt.grid(axis='y', alpha=0.3)
    
    plt.subplot(2, 2, 4)
    # 图例说明
    legend_text = "分类标准:\n\n"
    legend_text += "大螺母: 六边形, 面积>3000\n"
    legend_text += "小螺母: 六边形, 面积<3000\n"
    legend_text += "大垫片: 圆形, 面积>5000\n"
    legend_text += "小垫片: 圆形, 面积<5000\n"
    legend_text += "矩形零件: 四边形\n\n"
    legend_text += f"总计: {total}个零件"
    plt.text(0.1, 0.5, legend_text, fontsize=11, verticalalignment='center')
    plt.title('分类说明')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('parts_counting.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'parts_counting.png'")


def defect_detection():
    """
    应用2: 缺陷检测
    检测产品表面的缺陷（裂纹、划痕等）
    """
    print("\n" + "="*70)
    print("应用2: 缺陷检测")
    print("="*70)
    
    # 创建模拟产品图像
    img = np.ones((400, 600), dtype=np.uint8) * 200
    
    # 添加正常产品轮廓
    cv2.rectangle(img, (50, 50), (250, 350), 255, -1)
    cv2.rectangle(img, (350, 50), (550, 350), 255, -1)
    
    # 左侧产品：正常
    cv2.putText(img, 'OK', (120, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 100, 3)
    
    # 右侧产品：有缺陷
    # 添加裂纹
    cv2.line(img, (380, 100), (520, 180), 0, 3)
    cv2.line(img, (400, 250), (500, 320), 0, 3)
    # 添加划痕
    cv2.line(img, (420, 150), (480, 160), 0, 2)
    # 添加污点
    cv2.circle(img, (460, 220), 8, 0, -1)
    
    print("\n步骤1: 图像预处理")
    # 二值化
    _, binary = cv2.threshold(img, 220, 255, cv2.THRESH_BINARY)
    
    # 反转（缺陷为白色）
    defects = cv2.bitwise_not(binary)
    
    print("\n步骤2: 检测缺陷轮廓")
    contours, _ = cv2.findContours(defects, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  - 检测到{len(contours)}个潜在缺陷")
    
    print("\n步骤3: 分析缺陷")
    defect_list = []
    
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        
        # 过滤噪声（面积太小）
        if area < 20:
            continue
        
        # 计算缺陷特征
        perimeter = cv2.arcLength(contour, True)
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        extent = area / (w * h) if w * h > 0 else 0
        
        # 分类缺陷类型
        if aspect_ratio > 3 or aspect_ratio < 0.33:
            defect_type = "裂纹/划痕"
        elif extent > 0.7:
            defect_type = "污点"
        else:
            defect_type = "未知缺陷"
        
        defect_list.append({
            'contour': contour,
            'type': defect_type,
            'area': area,
            'position': (x, y)
        })
        
        print(f"  缺陷{len(defect_list)}: {defect_type}, 面积={area:.0f}, 位置=({x},{y})")
    
    # 判断产品质量
    left_defects = sum(1 for d in defect_list if d['position'][0] < 300)
    right_defects = sum(1 for d in defect_list if d['position'][0] >= 300)
    
    print(f"\n质量判定:")
    print(f"  左侧产品: {left_defects}个缺陷 - {'合格' if left_defects == 0 else '不合格'}")
    print(f"  右侧产品: {right_defects}个缺陷 - {'合格' if right_defects == 0 else '不合格'}")
    
    # 可视化
    fig = plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像\n(两个产品)')
    plt.axis('off')
    
    plt.subplot(2, 2, 2)
    plt.imshow(defects, cmap='gray')
    plt.title('缺陷提取\n(白色=缺陷)')
    plt.axis('off')
    
    plt.subplot(2, 2, 3)
    # 标记缺陷
    result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for defect in defect_list:
        cv2.drawContours(result, [defect['contour']], -1, (0, 0, 255), 2)
        x, y = defect['position']
        cv2.putText(result, defect['type'], (x, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    
    # 添加判定结果
    cv2.putText(result, 'OK' if left_defects == 0 else 'NG', 
               (120, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if left_defects == 0 else (0, 0, 255), 2)
    cv2.putText(result, 'OK' if right_defects == 0 else 'NG', 
               (420, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if right_defects == 0 else (0, 0, 255), 2)
    
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f'缺陷检测结果\n共{len(defect_list)}个缺陷')
    plt.axis('off')
    
    plt.subplot(2, 2, 4)
    # 缺陷统计
    defect_types = {}
    for defect in defect_list:
        dtype = defect['type']
        defect_types[dtype] = defect_types.get(dtype, 0) + 1
    
    if defect_types:
        types = list(defect_types.keys())
        counts = list(defect_types.values())
        plt.bar(types, counts, color=['red', 'orange', 'yellow'])
        plt.ylabel('数量')
        plt.title('缺陷类型统计')
        plt.grid(axis='y', alpha=0.3)
    else:
        plt.text(0.5, 0.5, '无缺陷', ha='center', va='center', fontsize=20)
        plt.title('缺陷统计')
    plt.xticks(rotation=15)
    
    plt.tight_layout()
    plt.savefig('defect_detection.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'defect_detection.png'")


def document_scanner():
    """
    应用3: 文档扫描与矫正
    检测文档边界并进行透视变换矫正
    """
    print("\n" + "="*70)
    print("应用3: 文档扫描与矫正")
    print("="*70)
    
    # 创建模拟倾斜文档
    img = np.ones((500, 600), dtype=np.uint8) * 150
    
    # 文档四个角点（透视变换）
    src_points = np.array([
        [100, 80],   # 左上
        [480, 120],  # 右上
        [450, 420],  # 右下
        [80, 380]    # 左下
    ], dtype=np.float32)
    
    # 创建文档内容
    doc = np.ones((400, 300), dtype=np.uint8) * 255
    cv2.putText(doc, 'Document', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
    cv2.putText(doc, 'Scanner', (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
    cv2.line(doc, (50, 250), (250, 250), 0, 2)
    cv2.putText(doc, 'Demo', (50, 320), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    
    # 透视变换到倾斜位置
    dst_points = np.array([[0, 0], [300, 0], [300, 400], [0, 400]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(dst_points, src_points)
    warped_doc = cv2.warpPerspective(doc, M, (img.shape[1], img.shape[0]))
    
    # 合成到背景
    mask = warped_doc > 200
    img[mask] = warped_doc[mask]
    
    print("\n步骤1: 边缘检测")
    # Canny边缘检测
    edges = cv2.Canny(img, 50, 150)
    
    # 膨胀增强边缘
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    print("\n步骤2: 查找文档轮廓")
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 按面积排序，找最大轮廓
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    doc_contour = None
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        
        # 文档应该是四边形
        if len(approx) == 4:
            doc_contour = approx
            break
    
    if doc_contour is None:
        print("  - 未找到文档轮廓")
        return
    
    print(f"  - 找到文档轮廓，4个角点")
    
    print("\n步骤3: 透视变换矫正")
    # 获取四个角点
    points = doc_contour.reshape(4, 2)
    
    # 排序角点：左上、右上、右下、左下
    rect = np.zeros((4, 2), dtype=np.float32)
    s = points.sum(axis=1)
    rect[0] = points[np.argmin(s)]  # 左上
    rect[2] = points[np.argmax(s)]  # 右下
    diff = np.diff(points, axis=1)
    rect[1] = points[np.argmin(diff)]  # 右上
    rect[3] = points[np.argmax(diff)]  # 左下
    
    # 目标矩形
    width, height = 300, 400
    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)
    
    # 计算透视变换矩阵
    M = cv2.getPerspectiveTransform(rect, dst)
    corrected = cv2.warpPerspective(img, M, (width, height))
    
    print("  - 透视变换完成")
    
    # 可视化
    fig = plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原始图像\n(倾斜文档)')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(edges, cmap='gray')
    plt.title('边缘检测')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    # 标记检测到的轮廓
    result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(result, [doc_contour], -1, (0, 255, 0), 3)
    # 标记角点
    for point in doc_contour:
        cv2.circle(result, tuple(point[0]), 8, (0, 0, 255), -1)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title('检测到的文档\n(绿色边界，红色角点)')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(corrected, cmap='gray')
    plt.title('矫正后的文档')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    # 对比：原始vs矫正
    comparison = np.hstack([
        cv2.resize(img, (200, 267)),
        cv2.resize(corrected, (200, 267))
    ])
    plt.imshow(comparison, cmap='gray')
    plt.title('对比\n左:原始 右:矫正')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    # 处理流程说明
    process_text = "处理流程:\n\n"
    process_text += "1. 边缘检测\n"
    process_text += "   使用Canny算法\n\n"
    process_text += "2. 轮廓检测\n"
    process_text += "   查找四边形轮廓\n\n"
    process_text += "3. 角点排序\n"
    process_text += "   确定四个角点位置\n\n"
    process_text += "4. 透视变换\n"
    process_text += "   矫正为矩形文档"
    plt.text(0.1, 0.5, process_text, fontsize=10, verticalalignment='center')
    plt.title('处理流程')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('document_scanner.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'document_scanner.png'")


def gesture_recognition():
    """
    应用4: 手势识别
    基于轮廓特征识别简单手势
    """
    print("\n" + "="*70)
    print("应用4: 手势识别")
    print("="*70)
    
    # 创建不同手势
    gestures = []
    
    # 手势1: 拳头（圆形）
    img1 = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(img1, (100, 100), 60, 255, -1)
    gestures.append(('拳头', img1))
    
    # 手势2: 手掌（五指张开）
    img2 = np.zeros((200, 200), dtype=np.uint8)
    # 手掌
    cv2.rectangle(img2, (60, 80), (140, 160), 255, -1)
    # 五指
    for x in [70, 85, 100, 115, 130]:
        cv2.rectangle(img2, (x-5, 40), (x+5, 80), 255, -1)
    gestures.append(('手掌', img2))
    
    # 手势3: 胜利手势（V字）
    img3 = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(img3, (70, 80), (130, 160), 255, -1)
    cv2.rectangle(img3, (75, 40), (90, 80), 255, -1)  # 食指
    cv2.rectangle(img3, (110, 40), (125, 80), 255, -1)  # 中指
    gestures.append(('胜利', img3))
    
    # 手势4: 点赞（竖起大拇指）
    img4 = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(img4, (80, 100), (120, 160), 255, -1)  # 手掌
    cv2.rectangle(img4, (70, 60), (110, 100), 255, -1)  # 大拇指
    gestures.append(('点赞', img4))
    
    print("\n分析各个手势:")
    
    results = []
    for gesture_name, img in gestures:
        # 查找轮廓
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            continue
        
        contour = max(contours, key=cv2.contourArea)
        
        # 计算特征
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        
        # 凸包缺陷（手指间的凹陷）
        hull_indices = cv2.convexHull(contour, returnPoints=False)
        if len(hull_indices) > 3:
            defects = cv2.convexityDefects(contour, hull_indices)
            num_defects = 0
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    if d > 1000:  # 深度阈值
                        num_defects += 1
        else:
            num_defects = 0
        
        # 实心度
        solidity = area / hull_area if hull_area > 0 else 0
        
        # 圆形度
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        # 外接矩形
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        print(f"\n  {gesture_name}:")
        print(f"    - 面积: {area:.0f}")
        print(f"    - 周长: {perimeter:.1f}")
        print(f"    - 凸包缺陷数: {num_defects}")
        print(f"    - 实心度: {solidity:.3f}")
        print(f"    - 圆形度: {circularity:.3f}")
        print(f"    - 长宽比: {aspect_ratio:.3f}")
        
        # 手势识别逻辑
        if circularity > 0.8 and solidity > 0.9:
            recognized = "拳头"
        elif num_defects >= 4:
            recognized = "手掌"
        elif num_defects == 1:
            recognized = "胜利"
        elif aspect_ratio < 0.7 and num_defects == 0:
            recognized = "点赞"
        else:
            recognized = "未知"
        
        print(f"    - 识别结果: {recognized}")
        
        results.append({
            'name': gesture_name,
            'img': img,
            'contour': contour,
            'hull': hull,
            'recognized': recognized,
            'features': {
                'defects': num_defects,
                'solidity': solidity,
                'circularity': circularity
            }
        })
    
    # 可视化
    fig = plt.figure(figsize=(16, 8))
    
    for i, result in enumerate(results):
        # 原始手势
        plt.subplot(2, 4, i+1)
        plt.imshow(result['img'], cmap='gray')
        plt.title(f"{result['name']}")
        plt.axis('off')
        
        # 轮廓分析
        plt.subplot(2, 4, i+5)
        vis = cv2.cvtColor(result['img'], cv2.COLOR_GRAY2BGR)
        cv2.drawContours(vis, [result['contour']], -1, (0, 255, 0), 2)
        cv2.drawContours(vis, [result['hull']], -1, (0, 0, 255), 2)
        plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        
        correct = "✓" if result['name'] == result['recognized'] else "✗"
        plt.title(f"识别: {result['recognized']} {correct}")
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('gesture_recognition.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n结果图已保存为 'gesture_recognition.png'")


def main():
    """主函数"""
    print("=" * 70)
    print("轮廓检测高级应用Demo")
    print("=" * 70)
    
    # 1. 零件计数与分类
    parts_counting_classification()
    
    # 2. 缺陷检测
    defect_detection()
    
    # 3. 文档扫描
    document_scanner()
    
    # 4. 手势识别
    gesture_recognition()
    
    print("\n" + "=" * 70)
    print("高级应用Demo运行完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
