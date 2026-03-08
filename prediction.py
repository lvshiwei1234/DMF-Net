'''

运行需更改的参数：
img_path=【】
mask_path=【】
from 【archsFARB】 import APUNet
parser.add_argument('--module_name', default='【archsFARB】', help="arch name")
model = 【archsFARB】.__dict__[config['arch']](config['num_classes'],
                                           config['input_channels'],
                                           config['deep_supervision'])
'''

import argparse
import os
import time

import cv2
import skimage
import torch
import torchvision
import yaml

import numpy as np
from PIL import Image
from albumentations.pytorch import ToTensorV2
from matplotlib import pyplot as plt
from torch.backends import cudnn
from albumentations.augmentations import transforms
import config


from nets.CompleteNet7 import CompleteNet
from albumentations.core.composition import Compose
from albumentations import Resize


def visualize(image, mask, original_image=None, original_mask=None):
    fontsize = 18

    if original_image is None and original_mask is None:
        f, ax = plt.subplots(2, 1, figsize=(8, 8))

        ax[0].imshow(image)
        ax[1].imshow(mask)
        plt.show()
    else:
        f, ax = plt.subplots(2, 2, figsize=(8, 8))

        ax[0, 0].imshow(original_image)
        ax[0, 0].set_title('Original image', fontsize=fontsize)

        ax[1, 0].imshow(original_mask)
        ax[1, 0].set_title('Original mask', fontsize=fontsize)

        ax[0, 1].imshow(image)
        ax[0, 1].set_title('Transformed image', fontsize=fontsize)

        ax[1, 1].imshow(mask)
        ax[1, 1].set_title('Transformed mask', fontsize=fontsize)
        plt.show()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default="ISIC2018_CompleteNet_woDS", help='model name')
    parser.add_argument('--input_w', default=256, type=int, help='image width')
    parser.add_argument('--input_h', default=256, type=int, help='image height')
    parser.add_argument('--arch', '-a', metavar='ARCH', default='CompleteNet')
    parser.add_argument('--module_name', default='CompleteNet7', help="arch name")#TODO:改名字
    args = parser.parse_args()
    return args


def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()


def main():
    args = parse_args()
    with open('models/%s/config.yml' % args.name, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    img_path = "inputs/ISIC2018/images/ISIC_0014854.jpg"#TODO:导入图片要改路径
    img_id = os.path.basename(img_path)
    print(img_id)
    assert os.path.exists(img_path), f"image {img_path} not found."
    mask_path = "inputs/ISIC2018/masks/0/ISIC_0014854_segmentation.png"#TODO:导入图片要改路径，改序号就行
    cudnn.benchmark = True
    # create model
    print("=> creating model %s" % config['arch'])
    # TODO:导入模型要改名字
    model = CompleteNet(base_channels=64).cuda()
    # print(args.module_name)
    # load image
    image= cv2.imread(img_path)
    mask = cv2.imread(mask_path)
    # load weights
    model.load_state_dict(torch.load('models/%s/model.pth' % config['name']))
    model.eval()  # 进入验证模式

    # from pil image to tensor and normalize
    data_transform = Compose([Resize(config['input_h'], config['input_w']),
                              transforms.Normalize()])
    transformed = data_transform(image=image,mask=mask)
    img = transformed['image']#256 256 3
    mask = transformed["mask"]
    transformed2 = data_transform[0](image=image)
    o_img = transformed2["image"]
    cv2.imwrite(os.path.join('outputs','orignal' +"_" + img_id),o_img)#TODO:原图片裁成同样大小输出
    cv2.imwrite(os.path.join('outputs', 'mask' +"_" + img_id), mask)#TODO:mask裁成同样大小输出
    # msk = transformed['mask']# 256 256
    # print(img.shape, msk.shape)
    # visualize(img, msk, original_image=image, original_mask=mask)
    # expand batch dimension
    #
    img = img.astype('float32') / 255#unit8 转换成 float32
    img = img.transpose(2, 0, 1)#3 256 256
    # mask = mask.astype('float32') / 255
    # mask = mask.transpose(2, 0, 1)
    img = torch.from_numpy(img)#转tensor
    img = torch.unsqueeze(img, dim=0)

    with torch.no_grad():
        model = model.cuda()
        img = img.cuda()
        t_start = time_synchronized()
        output = model(img)
        t_end = time_synchronized()
        print("inference time: {}".format(t_end - t_start))

        output = torch.sigmoid(output).cpu().numpy()
        output[output >= 0.5] = 1
        output[output < 0.5] = 0
        print(len(output))
        #TODO： 跑多张图片要改名字，否则会被覆盖，改那个数字
        cv2.imwrite(os.path.join('outputs', args.module_name+"_7" + img_id),
                                (output[0, 0] * 255).astype('uint8'))
    torch.cuda.empty_cache()

#TODO： 权重文件拖进来，名字是：models，模型必须和权重对上否则会报错，输出会在output文件里
if __name__ == '__main__':
    main()
