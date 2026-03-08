import torch
import torch.nn as nn


def build_target(target: torch.Tensor, num_classes: int = 2, ignore_index: int = -100):
    """
    将标签 [N, H, W] 或 [N, 1, H, W] 转为 one-hot [N, C, H, W]，并忽略指定类别
    """
    # 若标签为 [N, 1, H, W]，先 squeeze 成 [N, H, W]
    if target.dim() == 4 and target.size(1) == 1:
        target = target.squeeze(1)

    # 生成 one-hot: [N, H, W, C]
    one_hot = nn.functional.one_hot(target.clamp(min=0), num_classes).float()

    # 如果使用 ignore_index，需要设置对应位置为 0
    if ignore_index >= 0:
        mask = (target == ignore_index).unsqueeze(-1)  # [N, H, W, 1]
        one_hot[mask.expand_as(one_hot)] = 0

    # 变换维度为 [N, C, H, W]
    return one_hot.permute(0, 3, 1, 2).contiguous()



def dice_coeff(x: torch.Tensor, target: torch.Tensor, ignore_index: int = -100, epsilon=1e-6):
    # Average of Dice coefficient for all batches, or for a single mask
    d = 0.
    batch_size = x.shape[0]
    for i in range(batch_size):
        x_i = x[i].reshape(-1)
        t_i = target[i].reshape(-1)
        if ignore_index >= 0:
            roi_mask = torch.ne(t_i, ignore_index)
            x_i = x_i[roi_mask]
            t_i = t_i[roi_mask]
        inter = torch.dot(x_i, t_i)
        sets_sum = torch.sum(x_i) + torch.sum(t_i)
        if sets_sum == 0:
            sets_sum = 2 * inter

        d += (2 * inter + epsilon) / (sets_sum + epsilon)

    return d / batch_size


def multiclass_dice_coeff(x: torch.Tensor, target: torch.Tensor, ignore_index: int = -100, epsilon=1e-6):
    """Average of Dice coefficient for all classes"""
    dice = 0.
    for channel in range(x.shape[1]):
        dice += dice_coeff(x[:, channel, ...], target[:, channel, ...], ignore_index, epsilon)

    return dice / x.shape[1]


def dice_loss(x: torch.Tensor, target: torch.Tensor, multiclass: bool = False, ignore_index: int = -100):
    if multiclass:
        x = nn.functional.softmax(x, dim=1)
    else:
        x = torch.sigmoid(x)
    fn = multiclass_dice_coeff if multiclass else dice_coeff
    return 1 - fn(x, target, ignore_index=ignore_index)
