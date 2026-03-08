import torch
import torch.nn as nn
import torch.nn.functional as F
from dice_coefficient_loss import dice_loss, build_target
try:
    from LovaszSoftmax.pytorch.lovasz_losses import lovasz_hinge
except ImportError:
    pass

# 确保 __all__ 中只包含需要导出的损失类
__all__ = ['BCEDiceLoss', 'LovaszHingeLoss', 'MultiScaleLoss']
# 定义其他损失类
class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, input, target):
        bce = F.binary_cross_entropy_with_logits(input, target)
        smooth = 1e-5
        input = torch.sigmoid(input)
        num = target.size(0)
        input = input.view(num, -1)
        target = target.view(num, -1)
        intersection = (input * target)
        dice = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
        dice = 1 - dice.sum() / num
        return 0.5 * bce + dice

class LovaszHingeLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, input, target):
        input = input.squeeze(1)
        target = target.squeeze(1)
        loss = lovasz_hinge(input, target, per_image=True)
        return loss

#多尺度损失函数
class MultiScaleLoss(nn.Module):
    def __init__(self, loss_weight=None, num_classes=2, ignore_index=255):
        super(MultiScaleLoss, self).__init__()
        self.loss_weight = loss_weight
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, final_out, ra_outs, target):
        # squeeze target to [N, H, W] if it's [N, 1, H, W]
        if target.dim() == 4 and target.size(1) == 1:
            target = target.squeeze(1)

        # 计算最终输出的损失
        if self.num_classes == 1:
            # 二分类：使用BCE和Dice
            # 确保 target 维度与 final_out 匹配
            target_for_bce = target.unsqueeze(1) if target.dim() == 3 else target
            loss_final = F.binary_cross_entropy_with_logits(final_out, target_for_bce.float())

            # 为 dice_loss 准备 target
            if target.dim() == 3:
                dice_target = target.unsqueeze(1)
            else:
                dice_target = target
            loss_final += dice_loss(final_out, dice_target, multiclass=False, ignore_index=self.ignore_index)
        else:
            # 多分类：使用交叉熵和One-Hot
            dice_target = build_target(target, self.num_classes, self.ignore_index)
            loss_final = F.cross_entropy(final_out, target, ignore_index=self.ignore_index, weight=self.loss_weight)
            loss_final += dice_loss(final_out, dice_target, multiclass=True, ignore_index=self.ignore_index)

        # 计算反向注意力分支的损失
        loss_ra = 0.0
        ra_weights = [0.4, 0.2, 0.2, 0.1]

        for i, ra_out in enumerate(ra_outs):
            # 将 ra_out 上采样到 target 的尺寸（如果需要）
            if ra_out.shape[2:] != target.shape[1:]:
                ra_out_upsampled = F.interpolate(ra_out, size=target.shape[1:], mode='bilinear', align_corners=False)
            else:
                ra_out_upsampled = ra_out

            if self.num_classes == 1:
                # 确保 target 维度与 ra_out_upsampled 匹配
                target_for_bce = target.unsqueeze(1) if target.dim() == 3 else target
                ra_loss = F.binary_cross_entropy_with_logits(ra_out_upsampled, target_for_bce.float())

                # 为 dice_loss 准备 target
                if target.dim() == 3:
                    dice_target = target.unsqueeze(1)
                else:
                    dice_target = target
                ra_loss += dice_loss(ra_out_upsampled, dice_target, multiclass=False, ignore_index=self.ignore_index)
            else:
                ra_loss = F.cross_entropy(ra_out_upsampled, target, ignore_index=self.ignore_index,
                                          weight=self.loss_weight)
                ra_loss += dice_loss(ra_out_upsampled, dice_target, multiclass=True, ignore_index=self.ignore_index)

            loss_ra += ra_weights[i] * ra_loss

        return loss_final + loss_ra


# # 动态权重调整机制MultiScaleLoss
# class MultiScaleLoss(nn.Module):
#     def __init__(self, loss_weight=None, num_classes=2, ignore_index=255):
#         super(MultiScaleLoss, self).__init__()
#         self.loss_weight = loss_weight
#         self.num_classes = num_classes
#         self.ignore_index = ignore_index
#
#         # 边缘检测卷积核
#         self.edge_kernel = torch.tensor([
#             [-1, -1, -1],
#             [-1,  8, -1],
#             [-1, -1, -1]
#         ], dtype=torch.float32).reshape(1, 1, 3, 3).cuda()
#
#         # 特征级损失的卷积层
#         self.feature_conv = nn.Conv2d(1, 16, kernel_size=3, padding=1).cuda()
#
#         # 记录当前epoch，用于动态调整权重
#         self.current_epoch = 0
#         self.max_epochs = 150  # 默认最大训练轮数
#
#     def set_epoch(self, epoch, max_epochs=150):
#         """设置当前epoch和最大epoch数，用于动态调整权重"""
#         self.current_epoch = epoch
#         self.max_epochs = max_epochs
#
#     def compute_edge_loss(self, pred, target):
#         """计算边缘感知损失"""
#         # 提取预测和目标的边缘
#         pred_edge = F.conv2d(pred, self.edge_kernel, padding=1)
#         target_edge = F.conv2d(target.float(), self.edge_kernel, padding=1)
#
#         # 计算边缘损失
#         edge_loss = F.mse_loss(pred_edge, target_edge)
#         return edge_loss
#
#     def compute_feature_loss(self, pred, target):
#         """计算特征级损失"""
#         # 提取特征
#         pred_features = self.feature_conv(pred)
#         target_features = self.feature_conv(target.float())
#
#         # 计算特征损失
#         feature_loss = F.mse_loss(pred_features, target_features)
#         return feature_loss
#
#     def compute_sample_weights(self, pred, target):
#         """根据样本难度计算权重"""
#         # 计算预测与目标的差异
#         diff = torch.abs(pred.sigmoid() - target.float())
#
#         # 难样本有更大的差异，给予更高的权重
#         weights = 1.0 + torch.exp(diff.mean(dim=[1,2,3]) - 0.5)
#         return weights.view(-1, 1, 1, 1)
#
#     def forward(self, final_out, ra_outs, target):
#         # 动态计算主输出和辅助输出的权重
#         progress_ratio = min(self.current_epoch / (self.max_epochs * 0.8), 1.0)
#         main_weight = 0.5 + 0.5 * progress_ratio  # 从0.5逐渐增加到1.0
#         aux_weight = 1.0 - 0.5 * progress_ratio   # 从1.0逐渐减少到0.5
#
#         # 计算样本权重
#         sample_weights = self.compute_sample_weights(final_out, target)
#
#         # 计算最终输出的损失
#         if self.num_classes == 1:
#             # 二分类：使用BCE和Dice
#             loss_final = F.binary_cross_entropy_with_logits(final_out, target.float(), reduction='none')
#             loss_final = (loss_final * sample_weights).mean()
#             loss_final += dice_loss(final_out, target, multiclass=False, ignore_index=self.ignore_index)
#
#             # 添加边缘感知损失和特征级损失
#             edge_loss = self.compute_edge_loss(final_out, target)
#             feature_loss = self.compute_feature_loss(final_out, target)
#             loss_final += 0.1 * edge_loss + 0.05 * feature_loss
#
#         else:
#             # 多分类：使用交叉熵和One-Hot
#             dice_target = build_target(target, self.num_classes, self.ignore_index)
#             loss_final = F.cross_entropy(final_out, target, ignore_index=self.ignore_index,
#                                          weight=self.loss_weight, reduction='none')
#             loss_final = (loss_final * sample_weights.squeeze(1).squeeze(1)).mean()
#             loss_final += dice_loss(final_out, dice_target, multiclass=True, ignore_index=self.ignore_index)
#
#         # 计算反向注意力分支的损失
#         loss_ra = 0.0
#         # 根据层次深度设置权重，深层特征权重更高
#         ra_weights = [0.5, 0.3, 0.2, 0.1]  # 四个反向注意力输出的权重
#
#         for i, ra_out in enumerate(ra_outs):
#             # 将 ra_out 上采样到 target 的尺寸（如果需要）
#             if ra_out.shape[2:] != target.shape[2:]:
#                 ra_out_upsampled = F.interpolate(ra_out, size=target.shape[2:],
#                                                 mode='bilinear', align_corners=False)
#             else:
#                 ra_out_upsampled = ra_out
#
#             if self.num_classes == 1:
#                 ra_loss = F.binary_cross_entropy_with_logits(ra_out_upsampled, target.float())
#                 ra_loss += dice_loss(ra_out_upsampled, target, multiclass=False, ignore_index=self.ignore_index)
#             else:
#                 ra_loss = F.cross_entropy(ra_out_upsampled, target, ignore_index=self.ignore_index,
#                                          weight=self.loss_weight)
#                 ra_loss += dice_loss(ra_out_upsampled, dice_target, multiclass=True, ignore_index=self.ignore_index)
#
#             # 应用动态权重
#             loss_ra += ra_weights[i] * aux_weight * ra_loss
#
#         # 组合最终损失，主输出权重随训练进度增加
#         total_loss = main_weight * loss_final + loss_ra
#
#         return total_loss


