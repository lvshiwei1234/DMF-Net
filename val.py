import argparse
import os
from glob import glob

import cv2
import torch
import torch.backends.cudnn as cudnn
import yaml
from albumentations.augmentations import transforms
from albumentations.core.composition import Compose
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from nets.CompleteNet7 import CompleteNet
from dataset_PH2 import Dataset
from metrics import calculate_metrics
from utils import AverageMeter
from albumentations import RandomRotate90,Resize
import time

"""
需要指定文件名字
"""
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default='PH2_CompleteNet_woDS',
                        help='model name')

    args = parser.parse_args()

    return args


def main():
    args = parse_args()

    with open('models/%s/config.yml' % args.name, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    print('-'*20)
    for key in config.keys():
        print('%s: %s' % (key, str(config[key])))
    print('-'*20)

    cudnn.benchmark = True

    print("=> creating model %s" % config['arch'])
    model = CompleteNet(base_channels=64).cuda()

    # Data loading code
    img_ids = glob(os.path.join('inputs', config['dataset'], 'images', '*' + config['img_ext']))
    img_ids = [os.path.splitext(os.path.basename(p))[0] for p in img_ids]

    _, val_img_ids = train_test_split(img_ids, test_size=0.2, random_state=41)

    model.load_state_dict(torch.load('models/%s/model.pth' %
                                     config['name']))
    model.eval()

    val_transform = Compose([
        Resize(config['input_h'], config['input_w']),
        transforms.Normalize(),
    ])

    val_dataset = Dataset(
        img_ids=val_img_ids,
        img_dir=os.path.join('inputs', config['dataset'], 'images'),
        mask_dir=os.path.join('inputs', config['dataset'], 'masks'),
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

    iou_avg_meter = AverageMeter()
    dice_avg_meter = AverageMeter()
    accuracy_avg_meter = AverageMeter()
    sensitivity_avg_meter = AverageMeter()
    specificity_avg_meter = AverageMeter()
    gput = AverageMeter()
    cput = AverageMeter()

    count = 0
    for c in range(config['num_classes']):  # 为final_out创建目录
        os.makedirs(os.path.join('outputs', config['name'], str(c)), exist_ok=True)
    
    # 为ra_outs创建目录
    for i in range(4):  # ra_outs包含4个输出
        os.makedirs(os.path.join('outputs', config['name'], f'ra_out_{i}'), exist_ok=True)
        
    with torch.no_grad():
        for input, target, meta in tqdm(val_loader, total=len(val_loader)):
            input = input.cuda()
            target = target.cuda()
            model = model.cuda()

            # 模型预测，同时获取final_out和ra_outs
            output, ra_outs = model(input)  # 使用两个返回值
            
            # 处理final_out
            output = torch.sigmoid(output).cpu().numpy()
            output[output >= 0.5] = 1
            output[output < 0.5] = 0

            # 获取final_out的大小作为目标大小
            target_shape = output.shape[2:] if len(output.shape) > 3 else output.shape[1:]

            # 处理ra_outs (包含4个输出)
            ra_outputs = []
            for ra_out in ra_outs:
                # 调整ra_out的大小与final_out一致
                if ra_out.shape[2:] != target_shape:
                    ra_out = torch.nn.functional.interpolate(
                        ra_out, 
                        size=target_shape, 
                        mode='bilinear', 
                        align_corners=False
                    )
                
                ra_out = torch.sigmoid(ra_out).cpu().numpy()
                ra_out[ra_out >= 0.5] = 1
                ra_out[ra_out < 0.5] = 0
                ra_outputs.append(ra_out)

            iou, dice, accuracy, sensitivity, specificity = calculate_metrics(output, target)
            iou_avg_meter.update(iou, input.size(0))
            dice_avg_meter.update(dice, input.size(0))
            accuracy_avg_meter.update(accuracy, input.size(0))
            sensitivity_avg_meter.update(sensitivity, input.size(0))
            specificity_avg_meter.update(specificity, input.size(0))

            # 保存final_out结果
            for i in range(len(output)):
                for c in range(config['num_classes']):
                    cv2.imwrite(os.path.join('outputs', config['name'], str(c), meta['img_id'][i] + '.jpg'),
                                (output[i, c] * 255).astype('uint8'))
            
            # 保存ra_outs结果
            for ra_idx, ra_output in enumerate(ra_outputs):
                for i in range(len(ra_output)):
                    for c in range(config['num_classes']):
                        cv2.imwrite(os.path.join('outputs', config['name'], f'ra_out_{ra_idx}', meta['img_id'][i] + '.jpg'),
                                    (ra_output[i, c] * 255).astype('uint8'))

    print('IoU: %.5f' % iou_avg_meter.avg)
    print('Dice: %.5f' % dice_avg_meter.avg)
    print('Accuracy: %.5f' % accuracy_avg_meter.avg)
    print('Sensitivity: %.5f' % sensitivity_avg_meter.avg)
    print('Specificity: %.5f' % specificity_avg_meter.avg)

    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
