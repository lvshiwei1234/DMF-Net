import os
import cv2
import numpy as np
import argparse
import glob
from matplotlib import pyplot as plt
import matplotlib

# 设置matplotlib使用不需要中文的字体
matplotlib.rcParams['font.sans-serif'] = ['Arial']
matplotlib.rcParams['axes.unicode_minus'] = False


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='ISIC2018_CompleteNet_woDS',
                        help='model name')
    parser.add_argument('--img_id', default=None,
                        help='image ID to process')
    parser.add_argument('--mask_dir', default='inputs/ISIC2018/masks/0',
                        help='directory containing ground truth masks')
    parser.add_argument('--mask_ext', default='.png',
                        help='mask file extension')
    return parser.parse_args()


def main():
    args = parse_args()

    # 直接在代码中指定图像ID，如果命令行参数中提供了img_id，则使用命令行参数
    if args.img_id is None:
        # 在这里直接指定要处理的图像ID
        img_id = 'ISIC_0000156'  # 替换为你想要处理的图像ID
    else:
        img_id = args.img_id

    # 创建输出目录
    output_dir = os.path.join('outputs', args.name, 'boundary_comparison')
    os.makedirs(output_dir, exist_ok=True)

    # 检查掩码目录是否存在
    if not os.path.exists(args.mask_dir):
        print(f"掩码目录不存在: {args.mask_dir}")
        print(f"当前工作目录: {os.getcwd()}")
        print("请确保掩码目录存在或修改掩码目录路径")
        return

    # 尝试不同的掩码文件名格式
    mask_filename_formats = [
        f"{img_id}_segmentation{args.mask_ext}",  # 当前格式
        f"{img_id}{args.mask_ext}",             # 简单格式
        f"{img_id}_mask{args.mask_ext}"          # 另一种常见格式
    ]

    gt_mask_path = None
    for mask_format in mask_filename_formats:
        path = os.path.join(args.mask_dir, mask_format)
        if os.path.exists(path):
            gt_mask_path = path
            print(f"找到掩码文件: {gt_mask_path}")
            break

    # 如果仍然找不到掩码文件，尝试列出目录中的文件
    if gt_mask_path is None:
        print(f"无法找到掩码文件，尝试列出目录中的文件:")
        try:
            files = os.listdir(args.mask_dir)
            print(f"目录 {args.mask_dir} 中的文件:")
            for file in files:
                if img_id in file:
                    print(f"  - {file} (可能的匹配)")
                else:
                    print(f"  - {file}")
            
            # 尝试查找包含图像ID的任何文件
            matching_files = [f for f in files if img_id in f]
            if matching_files:
                gt_mask_path = os.path.join(args.mask_dir, matching_files[0])
                print(f"使用找到的最佳匹配: {gt_mask_path}")
            else:
                print("找不到任何匹配的掩码文件")
                return
        except Exception as e:
            print(f"列出目录内容时出错: {e}")
            return

    gt_mask = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
    if gt_mask is None:
        print(f"无法读取ground truth掩码: {gt_mask_path}")
        return

    # 二值化ground truth掩码
    _, gt_mask = cv2.threshold(gt_mask, 127, 255, cv2.THRESH_BINARY)

    # 读取final_out分割结果
    final_out_path = os.path.join('outputs', args.name, '0', img_id + '.jpg')
    if not os.path.exists(final_out_path):
        print(f"找不到final output掩码: {final_out_path}")
        return

    final_out = cv2.imread(final_out_path, cv2.IMREAD_GRAYSCALE)
    if final_out is None:
        print(f"无法读取final output掩码: {final_out_path}")
        return

    # 读取ra_outs分割结果
    ra_outs = []
    for i in range(4):
        ra_out_path = os.path.join('outputs', args.name, f'ra_out_{i}', img_id + '.jpg')
        if not os.path.exists(ra_out_path):
            print(f"找不到RA output掩码: {ra_out_path}")
            continue

        ra_out = cv2.imread(ra_out_path, cv2.IMREAD_GRAYSCALE)
        if ra_out is None:
            print(f"无法读取RA output掩码: {ra_out_path}")
            continue

        ra_outs.append((f"RA Out {i}", ra_out))

    # 创建一个彩色图像用于可视化
    # 确保所有图像大小一致
    height, width = gt_mask.shape

    # 调整final_out大小
    if final_out.shape != gt_mask.shape:
        final_out = cv2.resize(final_out, (width, height), interpolation=cv2.INTER_NEAREST)

    # 调整ra_outs大小
    for i in range(len(ra_outs)):
        name, mask = ra_outs[i]
        if mask.shape != gt_mask.shape:
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            ra_outs[i] = (name, mask)

    # 计算边界
    gt_contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_contours, _ = cv2.findContours(final_out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ra_contours = []
    for _, mask in ra_outs:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ra_contours.append(contours)

    # 创建可视化图像
    # 1. 单独的边界图
    gt_boundary = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.drawContours(gt_boundary, gt_contours, -1, (0, 255, 0), 2)  # 绿色表示ground truth

    final_boundary = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.drawContours(final_boundary, final_contours, -1, (0, 0, 255), 2)  # 红色表示final_out

    # 2. 组合边界图
    combined_boundary = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.drawContours(combined_boundary, gt_contours, -1, (0, 255, 0), 2)  # 绿色表示ground truth
    cv2.drawContours(combined_boundary, final_contours, -1, (0, 0, 255), 2)  # 红色表示final_out

    # 3. 创建ra_outs的边界图
    ra_boundaries = []
    for i, contours in enumerate(ra_contours):
        ra_boundary = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.drawContours(ra_boundary, gt_contours, -1, (0, 255, 0), 2)  # 绿色表示ground truth
        cv2.drawContours(ra_boundary, contours, -1, (255, 0, 0), 2)  # 蓝色表示ra_out
        ra_boundaries.append((f"RA Out {i}", ra_boundary))

    # 4. 创建完整的对比图
    # 计算需要的行数和列数
    n_images = 2 + len(ra_outs)  # GT + Final + RA outs
    n_cols = min(3, n_images)  # 每行最多3张图
    n_rows = (n_images + n_cols - 1) // n_cols

    plt.figure(figsize=(15, 5 * n_rows))

    # 添加ground truth
    plt.subplot(n_rows, n_cols, 1)
    plt.imshow(cv2.cvtColor(gt_boundary, cv2.COLOR_BGR2RGB))
    plt.title('Ground Truth')
    plt.axis('off')

    # 添加final_out - 使用英文标题避免中文字体问题
    plt.subplot(n_rows, n_cols, 2)
    plt.imshow(cv2.cvtColor(combined_boundary, cv2.COLOR_BGR2RGB))
    plt.title('Ground Truth (Green) vs Final Out (Red)')
    plt.axis('off')

    # 添加ra_outs - 使用英文标题避免中文字体问题
    for i, (name, boundary) in enumerate(ra_boundaries):
        plt.subplot(n_rows, n_cols, i + 3)
        plt.imshow(cv2.cvtColor(boundary, cv2.COLOR_BGR2RGB))
        plt.title(f'Ground Truth (Green) vs {name} (Blue)')
        plt.axis('off')

    # 保存图像
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{img_id}_boundary_comparison.png"), dpi=300)
    plt.close()

    print(f"边界比较已保存到 {os.path.join(output_dir, f'{img_id}_boundary_comparison.png')}")

    # 额外创建一个所有边界叠加的图像
    all_boundaries = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.drawContours(all_boundaries, gt_contours, -1, (0, 255, 0), 2)  # 绿色表示ground truth
    cv2.drawContours(all_boundaries, final_contours, -1, (0, 0, 255), 2)  # 红色表示final_out

    # 使用不同颜色绘制ra_outs的边界
    colors = [(255, 0, 0), (255, 255, 0), (0, 255, 255), (255, 0, 255)]  # 蓝色, 黄色, 青色, 品红色
    for i, contours in enumerate(ra_contours):
        if i < len(colors):
            cv2.drawContours(all_boundaries, contours, -1, colors[i], 2)

    # 保存所有边界叠加的图像
    cv2.imwrite(os.path.join(output_dir, f"{img_id}_all_boundaries.png"), all_boundaries)
    print(f"所有边界叠加已保存到 {os.path.join(output_dir, f'{img_id}_all_boundaries.png')}")


if __name__ == '__main__':
    main()