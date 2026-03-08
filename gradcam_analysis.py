import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import argparse
import yaml
from albumentations.augmentations import transforms
from albumentations.core.composition import Compose
from albumentations import Resize
from matplotlib import pyplot as plt
import matplotlib

# 设置matplotlib使用不需要中文的字体
matplotlib.rcParams['font.sans-serif'] = ['Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

from nets.CompleteNet7 import CompleteNet
from dataset import Dataset


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.hooks = []
        self.gradients = None
        self.activations = None

        # 注册钩子
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # 使用register_full_backward_hook替代register_backward_hook
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)  # 修改这一行

    def __call__(self, x, class_idx=None):
        # 前向传播
        b, c, h, w = x.size()

        # 获取模型输出
        final_out, ra_outs = self.model(x)

        if class_idx is None:
            class_idx = torch.argmax(final_out.view(b, -1), dim=1)

        # 清除之前的梯度
        self.model.zero_grad()

        # 反向传播
        one_hot = torch.zeros((b, 1, h, w), dtype=torch.float32, device=x.device)
        one_hot[:, 0, :, :] = 1.0
        final_out.backward(gradient=one_hot, retain_graph=True)

        # 计算权重
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # 生成CAM
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)  # ReLU激活，只保留正值

        # 归一化
        cam = F.interpolate(cam, size=(h, w), mode='bilinear', align_corners=False)
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)

        return cam, final_out, ra_outs


def apply_colormap(cam, img):
    """将CAM热图应用到原始图像上"""
    cam = cam.cpu().numpy().squeeze()
    cam = np.uint8(255 * cam)
    cam = cv2.applyColorMap(cam, cv2.COLORMAP_JET)

    img = img.permute(1, 2, 0).cpu().numpy()
    img = (img * 255).astype(np.uint8)

    # 将BGR转换为RGB
    cam = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)

    # 叠加热图和原图
    alpha = 0.5
    result = (1 - alpha) * img + alpha * cam
    result = result.astype(np.uint8)

    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='ISIC2018_CompleteNet_woDS',
                        help='model name')
    parser.add_argument('--img_id', default=None,
                        help='image ID to process')
    parser.add_argument('--target_layer', default='bottleneck',
                        choices=['bottleneck', 'encoder', 'decoder', 'final_conv'],
                        help='target layer for Grad-CAM')
    return parser.parse_args()


def main():
    args = parse_args()

    # 直接在代码中指定图像ID，如果命令行参数中提供了img_id，则使用命令行参数
    if args.img_id is None:
        # 在这里直接指定要处理的图像ID
        img_id = 'ISIC_0000156'  # 替换为你想要处理的图像ID
    else:
        img_id = args.img_id

    with open(f'models/{args.name}/config.yml', 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    print('-' * 20)
    for key in config.keys():
        print('%s: %s' % (key, str(config[key])))
    print('-' * 20)

    # 创建输出目录
    output_dir = os.path.join('outputs', args.name, 'gradcam')
    os.makedirs(output_dir, exist_ok=True)

    # 加载模型
    model = CompleteNet(base_channels=64).cuda()
    model.load_state_dict(torch.load(f'models/{args.name}/model.pth'))
    model.eval()

    # 选择目标层
    if args.target_layer == 'bottleneck':
        target_layer = model.encoder.bottleneck
    elif args.target_layer == 'encoder':
        target_layer = model.encoder.fusion_modules[-1]
    elif args.target_layer == 'decoder':
        target_layer = model.decoder.fused_decoder1
    elif args.target_layer == 'final_conv':
        target_layer = model.final_conv

    # 初始化GradCAM
    grad_cam = GradCAM(model, target_layer)

    # 数据预处理
    transform = Compose([
        Resize(config['input_h'], config['input_w']),
        transforms.Normalize(),
    ])

    # 加载图像
    img_path = os.path.join('inputs', config['dataset'], 'images', img_id + config['img_ext'])
    mask_path = os.path.join('inputs', config['dataset'], 'masks', '0', img_id + '_segmentation' + config['mask_ext'])

    if not os.path.exists(img_path):
        print(f"找不到图像: {img_path}")
        return

    # 读取原始图像用于可视化
    original_img = cv2.imread(img_path)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    # 读取掩码
    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    else:
        print(f"找不到掩码: {mask_path}")
        mask = None

    # 创建数据集实例来处理图像
    dataset = Dataset(
        img_ids=[img_id],
        img_dir=os.path.join('inputs', config['dataset'], 'images'),
        mask_dir=os.path.join('inputs', config['dataset'], 'masks'),
        img_ext=config['img_ext'],
        mask_ext=config['mask_ext'],
        num_classes=config['num_classes'],
        transform=transform)

    # 获取处理后的图像
    img, target, meta = dataset[0]
    # 将NumPy数组转换为PyTorch张量
    img = torch.from_numpy(img).cuda()  # 添加批次维度并移至GPU
    img = img.unsqueeze(0)  # 添加批次维度

    # 应用GradCAM
    with torch.enable_grad():  # 确保梯度计算开启
        cam, final_out, ra_outs = grad_cam(img)

    # 生成热图
    heatmap = apply_colormap(cam, img[0])

    # 调整final_out和ra_outs的大小
    final_out = torch.sigmoid(final_out).detach().cpu().numpy()  # 添加detach()
    final_out = (final_out[0, 0] * 255).astype(np.uint8)

    ra_outputs = []
    for ra_out in ra_outs:
        if ra_out.shape[2:] != (256, 256):
            ra_out = F.interpolate(ra_out, size=(256, 256), mode='bilinear', align_corners=False)
        ra_out = torch.sigmoid(ra_out).detach().cpu().numpy()  # 添加detach()
        ra_out = (ra_out[0, 0] * 255).astype(np.uint8)
        ra_outputs.append(ra_out)

    # 创建可视化图像
    plt.figure(figsize=(15, 10))

    # 原始图像
    plt.subplot(2, 3, 1)
    plt.imshow(original_img)
    plt.title('Original Image')
    plt.axis('off')

    # Grad-CAM热图
    plt.subplot(2, 3, 2)
    plt.imshow(heatmap)
    plt.title(f'Grad-CAM ({args.target_layer})')
    plt.axis('off')

    # 分割结果
    plt.subplot(2, 3, 3)
    plt.imshow(final_out, cmap='gray')
    plt.title('Final Output')
    plt.axis('off')

    # RA输出
    for i, ra_out in enumerate(ra_outputs):
        if i < 3:  # 只显示前3个RA输出
            plt.subplot(2, 3, 4 + i)
            plt.imshow(ra_out, cmap='gray')
            plt.title(f'RA Output {i}')
            plt.axis('off')

    # 保存图像
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{img_id}_{args.target_layer}_gradcam.png"), dpi=300)
    plt.close()

    # 单独保存热图
    cv2.imwrite(os.path.join(output_dir, f"{img_id}_{args.target_layer}_heatmap.png"),
                cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))

    print(f"Grad-CAM分析已保存到 {os.path.join(output_dir, f'{img_id}_{args.target_layer}_gradcam.png')}")
    print(f"热图已保存到 {os.path.join(output_dir, f'{img_id}_{args.target_layer}_heatmap.png')}")

    # 为不同层创建多个Grad-CAM可视化
    if args.target_layer == 'bottleneck':  # 如果用户选择了bottleneck，也生成其他层的可视化
        layers = {
            'encoder_stage1': model.encoder.fusion_modules[0],
            'encoder_stage2': model.encoder.fusion_modules[1],
            'encoder_stage3': model.encoder.fusion_modules[2],
            'decoder_stage1': model.decoder.fused_decoder1,
            'decoder_stage2': model.decoder.fused_decoder2,
            'decoder_stage3': model.decoder.fused_decoder3,
            'decoder_stage4': model.decoder.fused_decoder4
        }

        plt.figure(figsize=(15, 10))

        # 原始图像
        plt.subplot(2, 4, 1)
        plt.imshow(original_img)
        plt.title('Original Image')
        plt.axis('off')

        # 分割结果
        plt.subplot(2, 4, 2)
        plt.imshow(final_out, cmap='gray')
        plt.title('Final Output')
        plt.axis('off')

        # 为每个层生成Grad-CAM
        i = 3
        for name, layer in layers.items():
            if i <= 8:  # 只显示前6个层
                grad_cam = GradCAM(model, layer)
                with torch.enable_grad():
                    cam, _, _ = grad_cam(img)
                heatmap = apply_colormap(cam, img[0])
                
                plt.subplot(2, 4, i)
                plt.imshow(heatmap)
                plt.title(f'{name}')
                plt.axis('off')
                
                # 保存单独的热图
                cv2.imwrite(os.path.join(output_dir, f"{img_id}_{name}_heatmap.png"),
                            cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
                
                i += 1

        # 保存多层对比图
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{img_id}_multilayer_gradcam.png"), dpi=300)
        plt.close()

        print(f"多层Grad-CAM分析已保存到 {os.path.join(output_dir, f'{img_id}_multilayer_gradcam.png')}")


if __name__ == '__main__':
    main()