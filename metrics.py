import numpy as np
import torch
import torch.nn.functional as F
from medpy import metric



def iou_score(output, target):
    smooth = 1e-5

    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    intersection = (output_ & target_).sum()
    union = (output_ | target_).sum()
    iou = (intersection + smooth) / (union + smooth)
    dice = (2 * iou) / (iou+1)
    return iou, dice

def calculate_metrics(output, target):

    output_binary = np.where(output > 0.5, 1, 0)
    target_binary = np.where(target > 0.5, 1, 0)

    # 计算tp、fp、tn、fn
    tp = np.sum(np.logical_and(output_binary == 1, target_binary == 1))
    fp = np.sum(np.logical_and(output_binary == 1, target_binary == 0))
    tn = np.sum(np.logical_and(output_binary == 0, target_binary == 0))
    fn = np.sum(np.logical_and(output_binary == 0, target_binary == 1))

    intersection = tp
    union = tp + fp + fn
    iou = intersection / union

    numerator = 2 * tp
    denominator = 2 * tp + fp + fn
    dice = numerator / denominator

    accuracy = (tp + tn) / (tp + fp + tn + fn)

    sensitivity = tp / (tp + fn)

    specificity = tn / (tn + fp)

    return iou, dice, accuracy, sensitivity, specificity

# 计算交并比（IoU）
def calculate_iou(tp, fp, tn, fn):
    intersection = tp
    union = tp + fp + fn
    iou = intersection / union
    return iou

# 计算Dice系数（F1分数）
def calculate_dice(tp, fp, tn, fn):
    numerator = 2 * tp
    denominator = 2 * tp + fp + fn
    dice = numerator / denominator
    return dice

# 计算准确率（Accuracy）
def calculate_accuracy(tp, fp, tn, fn):
    accuracy = (tp + tn) / (tp + fp + tn + fn)
    return accuracy

# 计算敏感性（Sensitivity），也称为召回率（Recall）
def calculate_sensitivity(tp, fp, tn, fn):
    sensitivity = tp / (tp + fn)
    return sensitivity

# 计算特异性（Specificity）
def calculate_specificity(tp, fp, tn, fn):
    specificity = tn / (tn + fp)
    return specificity


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    elif pred.sum() > 0 and gt.sum() == 0:
        return 1, 0
    else:
        return 0, 0


