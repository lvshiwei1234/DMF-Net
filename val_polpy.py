
import argparse
import os
from glob import glob
import cv2
import torch
import torch.backends.cudnn as cudnn
import yaml
from albumentations.augmentations import transforms
from albumentations.core.composition import Compose
from tqdm import tqdm
from nets.CompleteNet7 import CompleteNet

from dataset_Polyp import Dataset
from metrics import calculate_metrics
from utils import AverageMeter
from albumentations import Resize

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default='Polyp_CompleteNet_woDS',
                        help='model name')

    args = parser.parse_args()

    return args


def main():
    args = parse_args()

    # 加载配置文件
    with open('models/%s/config.yml' % args.name, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    print('-'*20)
    for key in config.keys():
        print('%s: %s' % (key, str(config[key])))
    print('-'*20)

    cudnn.benchmark = True

    print("=> creating model %s" % config['arch'])
    model = CompleteNet(base_channels=64)
    model = model.cuda()

    # 修改图像路径
    img_dir = r'D:\LSW\completenet\inputs\TestDataset\CVC-300\images'
    mask_dir = r'D:\LSW\completenet\inputs\TestDataset\CVC-300\masks'

    # 加载所有图像
    img_ids = glob(os.path.join(img_dir, '*' + config['img_ext']))
    img_ids = [os.path.splitext(os.path.basename(p))[0] for p in img_ids]


    # 所有图像作为验证集
    val_img_ids = img_ids


    # 加载模型权重
    model.load_state_dict(torch.load('models/%s/model.pth' % config['name']))
    model.eval()

    # 数据增强和转换
    val_transform = Compose([
        Resize(config['input_h'], config['input_w']),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 创建验证集
    val_dataset = Dataset(
        img_ids=val_img_ids,
        img_dir=img_dir,
        mask_dir=mask_dir,
        img_ext=config['img_ext'],
        mask_ext=config['mask_ext'],
        num_classes=config['num_classes'],
        transform=val_transform)

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        drop_last=False)

    # 初始化指标
    iou_avg_meter = AverageMeter()
    dice_avg_meter = AverageMeter()
    accuracy_avg_meter = AverageMeter()
    sensitivity_avg_meter = AverageMeter()
    specificity_avg_meter = AverageMeter()

    # 创建输出目录
    for c in range(config['num_classes']):
        os.makedirs(os.path.join('outputs', config['name'], str(c)), exist_ok=True)

    # 推理过程
    with torch.no_grad():
        for input, target, meta in tqdm(val_loader, total=len(val_loader)):
            input = input.cuda()
            target = target.cuda()
            model = model.cuda()


            # 模型预测
            output, _ = model(input)  # 只使用第一个返回值
            output = torch.sigmoid(output).cpu().numpy()
            output[output >= 0.5] = 1
            output[output < 0.5] = 0


            # 计算指标
            iou, dice, accuracy, sensitivity, specificity = calculate_metrics(output, target)
            iou_avg_meter.update(iou, input.size(0))
            dice_avg_meter.update(dice, input.size(0))
            accuracy_avg_meter.update(accuracy, input.size(0))
            sensitivity_avg_meter.update(sensitivity, input.size(0))
            specificity_avg_meter.update(specificity, input.size(0))

            # # 保存结果
            # for i in range(len(output)):
            #     for c in range(config['num_classes']):
            #         cv2.imwrite(os.path.join('outputs', config['name'], str(c), meta['img_id'][i] + '.jpg'),
            #                     (output[i, c] * 255).astype('uint8'))

    # 打印最终结果
    print('IoU: %.5f' % iou_avg_meter.avg)
    print('Dice: %.5f' % dice_avg_meter.avg)
    print('Accuracy: %.5f' % accuracy_avg_meter.avg)
    print('Sensitivity: %.5f' % sensitivity_avg_meter.avg)
    print('Specificity: %.5f' % specificity_avg_meter.avg)

    # 清理GPU缓存
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
