"""
Canny边缘检测教学Demo
作者：OpenCV学习示例
功能：演示Canny边缘检测算法的使用和原理
"""

import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# 设置matplotlib支持中文显示
# 根据操作系统选择合适的中文字体
import platform
system = platform.system()
if system == 'Darwin':  # macOS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'STHeiti']
elif system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
else:  # Linux
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Droid Sans Fallback', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def canny_edge_detection_basic():
    """
    基础Canny边缘检测示例
    """
    # 1. 读取图像
    img = cv2.imread('test_image.jpg')
    
    # 如果没有测试图像，创建一个简单的测试图像
    if img is None:
        print("未找到测试图像，创建示例图像...")
        img = create_test_image()
    
    # 2. 转换为灰度图（Canny算法需要灰度图）
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3. 应用高斯模糊去噪（可选但推荐）
    # 参数：(5,5)是高斯核大小，1.4是标准差
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    
    # 4. Canny边缘检测
    # 参数说明：
    # - blurred: 输入图像
    # - 50: 低阈值（threshold1）
    # - 150: 高阈值（threshold2）
    # - apertureSize=3: Sobel算子的孔径大小
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
    
    # 5. 显示结果
    display_results(img, gray, blurred, edges)
    
    return edges


def canny_with_different_thresholds():
    """
    演示不同阈值对Canny边缘检测的影响
    """
    # 读取或创建图像
    img = cv2.imread('test_image.jpg')
    if img is None:
        img = create_test_image()
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    
    # 使用不同的阈值组合
    thresholds = [
        (30, 90, "低阈值(30,90)"),
        (50, 150, "中等阈值(50,150)"),
        (100, 200, "高阈值(100,200)")
    ]
    
    plt.figure(figsize=(15, 5))
    
    # 显示原图
    plt.subplot(1, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('原始图像')
    plt.axis('off')
    
    # 显示不同阈值的结果
    for idx, (low, high, title) in enumerate(thresholds, 2):
        edges = cv2.Canny(blurred, low, high)
        plt.subplot(1, 4, idx)
        plt.imshow(edges, cmap='gray')
        plt.title(title)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('canny_thresholds_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("不同阈值对比图已保存为 'canny_thresholds_comparison.png'")


def canny_step_by_step():
    """
    逐步展示Canny算法的各个步骤
    """
    # 读取或创建图像
    img = cv2.imread('test_image.jpg')
    if img is None:
        img = create_test_image()
    
    # 步骤1：转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 步骤2：高斯模糊降噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    
    # 步骤3：计算梯度（使用Sobel算子）
    # 计算x方向梯度
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    # 计算y方向梯度
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    
    # 计算梯度幅值
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    gradient_magnitude = np.uint8(gradient_magnitude / gradient_magnitude.max() * 255)
    
    # 步骤4：非极大值抑制（Canny内部完成）
    # 步骤5：双阈值检测和边缘连接
    edges = cv2.Canny(blurred, 50, 150)
    
    # 显示各个步骤
    plt.figure(figsize=(18, 10))
    
    steps = [
        (img, '1. 原始图像', 'color'),
        (gray, '2. 灰度图', 'gray'),
        (blurred, '3. 高斯模糊', 'gray'),
        (np.abs(sobelx), '4a. X方向梯度', 'gray'),
        (np.abs(sobely), '4b. Y方向梯度', 'gray'),
        (gradient_magnitude, '4c. 梯度幅值', 'gray'),
        (edges, '5. Canny边缘检测结果', 'gray')
    ]
    
    for idx, (image, title, cmap_type) in enumerate(steps, 1):
        plt.subplot(2, 4, idx)
        if cmap_type == 'color':
            plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(image, cmap='gray')
        plt.title(title)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('canny_step_by_step.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("Canny算法步骤图已保存为 'canny_step_by_step.png'")


def interactive_canny_demo():
    """
    交互式Canny边缘检测（使用滑动条调整参数）
    """
    # 读取或创建图像
    img = cv2.imread('test_image.jpg')
    if img is None:
        img = create_test_image()
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    
    # 创建窗口
    window_name = 'Canny边缘检测 - 调整参数'
    cv2.namedWindow(window_name)
    
    # 创建滑动条
    cv2.createTrackbar('低阈值', window_name, 50, 255, lambda x: None)
    cv2.createTrackbar('高阈值', window_name, 150, 255, lambda x: None)
    
    print("使用滑动条调整阈值参数，按 'q' 键退出")
    
    while True:
        # 获取当前滑动条的值
        low_threshold = cv2.getTrackbarPos('低阈值', window_name)
        high_threshold = cv2.getTrackbarPos('高阈值', window_name)
        
        # 确保高阈值大于低阈值
        if high_threshold < low_threshold:
            high_threshold = low_threshold
            cv2.setTrackbarPos('高阈值', window_name, high_threshold)
        
        # 应用Canny边缘检测
        edges = cv2.Canny(blurred, low_threshold, high_threshold)
        
        # 创建并排显示
        combined = np.hstack([gray, edges])
        
        # 添加文字说明
        cv2.putText(combined, f'Low: {low_threshold}, High: {high_threshold}', 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow(window_name, combined)
        
        # 按'q'退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()


def create_test_image():
    """
    创建一个测试图像（包含各种形状和边缘）
    """
    # 创建白色背景
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # 绘制各种形状
    # 矩形
    cv2.rectangle(img, (50, 50), (200, 150), (0, 0, 255), 3)
    cv2.rectangle(img, (250, 50), (400, 150), (0, 255, 0), -1)
    
    # 圆形
    cv2.circle(img, (500, 100), 50, (255, 0, 0), 3)
    
    # 线条
    cv2.line(img, (50, 200), (550, 200), (128, 128, 128), 2)
    cv2.line(img, (50, 250), (550, 300), (64, 64, 64), 3)
    
    # 多边形
    pts = np.array([[100, 300], [150, 250], [200, 300], [200, 350], [100, 350]], np.int32)
    cv2.polylines(img, [pts], True, (255, 128, 0), 2)
    
    # 文字
    cv2.putText(img, 'Edge Detection', (250, 350), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # 添加一些噪声
    noise = np.random.randint(0, 50, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    # 保存测试图像
    cv2.imwrite('test_image.jpg', img)
    print("已创建测试图像 'test_image.jpg'")
    
    return img


def display_results(original, gray, blurred, edges):
    """
    显示处理结果的辅助函数
    """
    plt.figure(figsize=(16, 4))
    
    plt.subplot(1, 4, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title('原始图像')
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('灰度图')
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.imshow(blurred, cmap='gray')
    plt.title('高斯模糊')
    plt.axis('off')
    
    plt.subplot(1, 4, 4)
    plt.imshow(edges, cmap='gray')
    plt.title('Canny边缘检测')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('canny_basic_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("基础结果图已保存为 'canny_basic_result.png'")


def main():
    """
    主函数：运行所有示例
    """
    print("=" * 60)
    print("Canny边缘检测教学Demo")
    print("=" * 60)
    
    print("\n1. 运行基础Canny边缘检测...")
    canny_edge_detection_basic()
    
    print("\n2. 对比不同阈值的效果...")
    canny_with_different_thresholds()
    
    print("\n3. 展示Canny算法各个步骤...")
    canny_step_by_step()
    
    print("\n4. 启动交互式演示（可选）...")
    response = input("是否启动交互式演示？(y/n): ")
    if response.lower() == 'y':
        interactive_canny_demo()
    
    print("\n" + "=" * 60)
    print("Demo运行完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
