import torch
import torch.nn as nn
import torch.nn.functional as F
from nets.pvt_v2 import pvt_v2_b2

class LKA(nn.Module):
    def __init__(self, dim):
        super(LKA, self).__init__()
        self.conv0 = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.conv_dilated = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=4, groups=dim, dilation=2)
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)
        attn = self.conv_dilated(attn)
        attn = self.conv1(attn)
        return u * attn

class PFC(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super(PFC, self).__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(channels)
        )
        self.lka = LKA(channels)
        self.pointwise = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        x = self.input_layer(x)
        residual = x
        x = self.lka(x)
        x += residual
        x = self.pointwise(x)
        return x

class GroupBatchnorm2d(nn.Module):
    def __init__(self, c_num, group_num=16, eps=1e-10):
        super(GroupBatchnorm2d, self).__init__()
        assert c_num >= group_num
        self.group_num = group_num
        self.weight = nn.Parameter(torch.randn(c_num, 1, 1))
        self.bias = nn.Parameter(torch.zeros(c_num, 1, 1))
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.size()
        x = x.reshape(N, self.group_num, -1)  # 替换原来的 view
        mean = x.mean(dim=2, keepdim=True)
        std = x.std(dim=2, keepdim=True)
        x = (x - mean) / (std + self.eps)
        x = x.reshape(N, C, H, W)
        return x * self.weight + self.bias


class SRU(nn.Module):
    def __init__(self, channels, group_num=16, gate_threshold=0.5):
        super(SRU, self).__init__()
        self.gn = GroupBatchnorm2d(channels, group_num=group_num)
        self.gate_threshold = gate_threshold
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        gn_x = self.gn(x)
        w_gamma = self.gn.weight / torch.sum(self.gn.weight)
        w_gamma = w_gamma.view(1, -1, 1, 1)
        reweights = self.sigmoid(gn_x * w_gamma)
        info_mask = reweights >= self.gate_threshold
        noninfo_mask = reweights < self.gate_threshold
        x1 = info_mask * gn_x
        x2 = noninfo_mask * gn_x
        return self.reconstruct(x1, x2)

    def reconstruct(self, x1, x2):
        x11, x12 = torch.split(x1, x1.size(1) // 2, dim=1)
        x21, x22 = torch.split(x2, x2.size(1) // 2, dim=1)
        return torch.cat([x11 + x22, x12 + x21], dim=1)

class MultiScaleSRU(nn.Module):
    def __init__(self, channels):
        super(MultiScaleSRU, self).__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1, padding=0),
                SRU(channels)
            ),
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                SRU(channels)
            ),
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=5, padding=2),
                SRU(channels)
            )
        ])
        self.attention_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, len(self.branches), kernel_size=1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        branch_outputs = [branch(x) for branch in self.branches]
        stacked = torch.stack(branch_outputs, dim=1)
        combined = torch.sum(stacked, dim=1)
        attention_weights = self.attention_fc(combined)
        weighted = stacked * attention_weights.unsqueeze(2)
        out = torch.sum(weighted, dim=1)
        return out

class LightweightDynamicCRU(nn.Module):
    def __init__(self, channels, reduction=4):
        super(LightweightDynamicCRU, self).__init__()
        reduced_channels = max(1, channels // reduction)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        scale = self.global_pool(x)
        scale = self.fc(scale)
        return x * scale

class FusedMultiScaleSRU_CRU(nn.Module):
    def __init__(self, channels, reduction=4):
        super(FusedMultiScaleSRU_CRU, self).__init__()
        self.ms_sru = MultiScaleSRU(channels)
        self.dynamic_cru = LightweightDynamicCRU(channels, reduction)

    def forward(self, x):
        x = self.ms_sru(x)
        x = self.dynamic_cru(x)
        return x

class FusionEncoder(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, stages=4):
        super().__init__()
        self.stages = stages

        self.pfc = PFC(channels=base_channels)

        self.pvt = pvt_v2_b2()
        # checkpoint = torch.load("./pvt_v2_b2.pth")
        checkpoint = torch.load("D:/LSW/completenet/nets/pvt_v2_b2.pth")
        self.pvt.load_state_dict(checkpoint)

        self.pvt = torch.nn.Sequential(*list(self.pvt.children()))[:-1]
        for i in [1, 4, 7, 10]:
            self.pvt[i] = torch.nn.Sequential(*list(self.pvt[i].children()))

        self.fusion_modules = nn.ModuleList([
            FusedMultiScaleSRU_CRU(channels=base_channels * (2 ** i))
            for i in range(stages)
        ])

        pvt_channels = [64, 128, 320, 512]
        self.trans_convs = nn.ModuleList([
            nn.Conv2d(pvt_channels[i], base_channels * (2 ** i), 1)
            for i in range(stages)
        ])

        self.combine_convs = nn.ModuleList([
            nn.Conv2d(base_channels * (2 ** i) * 2, base_channels * (2 ** i), 1)
            for i in range(stages)
        ])

        self.downsample = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(base_channels * (2 ** i), base_channels * (2 ** (i + 1)), kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(base_channels * (2 ** (i + 1))),
                nn.ReLU(inplace=True)
            ) for i in range(stages - 1)
        ])

        self.bottleneck = FusedMultiScaleSRU_CRU(channels=base_channels * (2 ** (stages - 1)))

    def get_pvt_features(self, x):
        pyramid = []
        B = x.shape[0]
        for i, module in enumerate(self.pvt):
            if i in [0, 3, 6, 9]:
                x, H, W = module(x)
            elif i in [1, 4, 7, 10]:
                for sub_module in module:
                    x = sub_module(x, H, W)
            else:
                x = module(x)
                x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
                pyramid.append(x)
        return pyramid

    def forward(self, x):
        pfc_feat = self.pfc(x)
        pvt_feats = self.get_pvt_features(x)

        skip_connections = []
        current_fusion = pfc_feat

        for i in range(self.stages):
            pvt_feat = self.trans_convs[i](pvt_feats[i])
            fused_feat = self.fusion_modules[i](current_fusion)

            if fused_feat.shape[2:] != pvt_feat.shape[2:]:
                fused_feat = F.interpolate(fused_feat, size=pvt_feat.shape[2:], mode='bilinear', align_corners=False)

            combined = torch.cat([fused_feat, pvt_feat], dim=1)
            combined = self.combine_convs[i](combined)
            current_fusion = fused_feat + combined

            skip_connections.append(current_fusion)

            if i < self.stages - 1:
                current_fusion = self.downsample[i](current_fusion)

        bottleneck_out = self.bottleneck(current_fusion)

        return bottleneck_out, skip_connections

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.bn(x)
        return x

class aggregation(nn.Module):
    def __init__(self, channel):
        super(aggregation, self).__init__()
        self.relu = nn.ReLU(True)

        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_upsample1 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample2 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample3 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample4 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample5 = BasicConv2d(2 * channel, 2 * channel, 3, padding=1)

        self.conv_concat2 = BasicConv2d(2 * channel, 2 * channel, 3, padding=1)
        self.conv_concat3 = BasicConv2d(3 * channel, 3 * channel, 3, padding=1)
        self.conv4 = BasicConv2d(3 * channel, 3 * channel, 3, padding=1)
        self.conv5 = nn.Conv2d(3 * channel, 1, 1)

    def forward(self, x1, x2, x3):
        # 确保特征图尺寸一致
        # 获取目标尺寸 - 使用x3的尺寸作为参考
        target_size_x3 = x3.shape[2:]
        target_size_x2 = x2.shape[2:]

        # 确保x1上采样后与x2尺寸一致
        x1_up = self.upsample(x1)
        if x1_up.shape[2:] != target_size_x2:
            x1_up = F.interpolate(x1_up, size=target_size_x2, mode='bilinear', align_corners=True)

        # 确保x1上采样两次后与x3尺寸一致
        x1_up2 = self.upsample(x1_up)
        if x1_up2.shape[2:] != target_size_x3:
            x1_up2 = F.interpolate(x1_up2, size=target_size_x3, mode='bilinear', align_corners=True)

        # 确保x2上采样后与x3尺寸一致
        x2_up = self.upsample(x2)
        if x2_up.shape[2:] != target_size_x3:
            x2_up = F.interpolate(x2_up, size=target_size_x3, mode='bilinear', align_corners=True)

        x1_1 = x1
        x2_1 = self.conv_upsample1(x1_up) * x2
        x3_1 = self.conv_upsample2(x1_up2) * self.conv_upsample3(x2_up) * x3

        # 确保x1_1上采样后与x2_1尺寸一致
        x1_1_up = self.upsample(x1_1)
        if x1_1_up.shape[2:] != x2_1.shape[2:]:
            x1_1_up = F.interpolate(x1_1_up, size=x2_1.shape[2:], mode='bilinear', align_corners=True)

        x2_2 = torch.cat((x2_1, self.conv_upsample4(x1_1_up)), 1)
        x2_2 = self.conv_concat2(x2_2)

        # 确保x2_2上采样后与x3_1尺寸一致
        x2_2_up = self.upsample(x2_2)
        if x2_2_up.shape[2:] != x3_1.shape[2:]:
            x2_2_up = F.interpolate(x2_2_up, size=x3_1.shape[2:], mode='bilinear', align_corners=True)

        x3_2 = torch.cat((x3_1, self.conv_upsample5(x2_2_up)), 1)
        x3_2 = self.conv_concat3(x3_2)

        x = self.conv4(x3_2)
        x = self.conv5(x)

        return x

class FusionDecoder(nn.Module):
    def __init__(self, base_channels=64):
        super(FusionDecoder, self).__init__()
        # 降维：将 f4 和 f3 通道数降低至 base_channels
        self.f4_reduction = nn.Conv2d(base_channels * 8, base_channels, kernel_size=1)
        self.f3_reduction = nn.Conv2d(base_channels * 4, base_channels, kernel_size=1)
        self.f2_reduction = nn.Conv2d(base_channels * 2, base_channels, kernel_size=1)
        self.f1_reduction = nn.Conv2d(base_channels, base_channels, kernel_size=1)  # 新增f1的降维
        self.bottleneck_reduction = nn.Conv2d(base_channels * 8, base_channels, kernel_size=1)

        # 添加通道调整层，用于特征融合
        self.f4_channel_adjust = nn.Conv2d(base_channels * 8, base_channels * 4, kernel_size=1)
        self.f3_channel_adjust = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=1)
        self.f2_channel_adjust = nn.Conv2d(base_channels * 2, base_channels, kernel_size=1)
        self.f1_channel_adjust = nn.Conv2d(base_channels, base_channels, kernel_size=1)  # 新增f1的通道调整

        # PD部分
        self.agg = aggregation(channel=base_channels)

        # 反卷积分支
        self.de4_dconv = nn.Sequential(
            nn.Conv2d(base_channels * 8, base_channels * 4, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de4_conv1 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de4_conv2 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de4_conv3 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1)
        )

        self.de3_dconv = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de3_conv1 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de3_conv2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de3_conv3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1)
        )

        self.de2_dconv = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de2_conv1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de2_conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de2_conv3 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1)
        )
        # 新增Stage 1的反卷积分支
        self.de1_dconv = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de1_conv1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de1_conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.de1_conv3 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1)
        )

        # 输出卷积层
        self.ra4_conv = nn.Conv2d(base_channels * 4, 1, kernel_size=1)
        self.ra3_conv = nn.Conv2d(base_channels * 2, 1, kernel_size=1)
        self.ra2_conv = nn.Conv2d(base_channels, 1, kernel_size=1)
        self.ra1_conv = nn.Conv2d(base_channels, 1, kernel_size=1)  # 新增Stage 1的输出卷积

        # 特征增强模块
        self.fused_decoder4 = FusedMultiScaleSRU_CRU(channels=base_channels * 4)
        self.fused_decoder3 = FusedMultiScaleSRU_CRU(channels=base_channels * 2)
        self.fused_decoder2 = FusedMultiScaleSRU_CRU(channels=base_channels)
        self.fused_decoder1 = FusedMultiScaleSRU_CRU(channels=base_channels)

        self.sigmoid = nn.Sigmoid()

    def forward(self, bottleneck_out, skip_connections):
        # 获取跳跃连接
        f1, f2, f3, f4 = skip_connections

        # 调整通道数
        f4_adjusted = self.f4_channel_adjust(f4)  # 将通道数从512调整为256
        f3_adjusted = self.f3_channel_adjust(f3)  # 将通道数从256调整为128
        f2_adjusted = self.f2_channel_adjust(f2)  # 将通道数从128调整为64
        f1_adjusted = self.f1_channel_adjust(f1)

        # 降维处理
        f4_reduced = self.f4_reduction(f4)  # 输出 (base_channels, H, W)
        f3_reduced = self.f3_reduction(f3)
        f2_reduced = self.f2_reduction(f2)
        f1_reduced = self.f1_reduction(f1)  # 新增：降维处理f1
        bottleneck_reduced = self.bottleneck_reduction(bottleneck_out)

        # 首先获取目标尺寸
        target_size_f4 = f4_reduced.shape[2:]
        target_size_f3 = f3_reduced.shape[2:]

        # 确保bottleneck_reduced与f4_reduced尺寸一致
        if bottleneck_reduced.shape[2:] != target_size_f4:
            bottleneck_reduced = F.interpolate(bottleneck_reduced, size=target_size_f4,
                                               mode='bilinear', align_corners=False)

        # PD部分 - 聚合bottleneck_out, f4, f3
        pd_out = self.agg(bottleneck_reduced, f4_reduced, f3_reduced)

        # Stage 4 - 融合f4和bottleneck_out
        # 将bottleneck_out上采样到f4的尺寸
        if bottleneck_out.shape[2:] != f4.shape[2:]:
            bottleneck_up = F.interpolate(bottleneck_out, size=f4.shape[2:], mode='bilinear', align_corners=False)
        else:
            bottleneck_up = bottleneck_out

        # 生成反向注意力权重
        crop4 = F.interpolate(pd_out, size=f4.shape[2:], mode='bilinear', align_corners=False)
        ra4 = 1 - self.sigmoid(crop4)

        # 特征融合和增强
        dx4_1 = self.de4_dconv(bottleneck_up)
        dx4 = dx4_1 + f4_adjusted
        dx4 = self.de4_conv1(dx4)
        dx4 = self.de4_conv2(dx4)
        ra4_exp = ra4.expand_as(dx4)
        out_dx4 = self.de4_conv3(ra4_exp * dx4) + crop4
        out_dx4 = self.fused_decoder4(out_dx4)

        # Stage 3
        crop3 = F.interpolate(pd_out, size=f3.shape[2:], mode='bilinear', align_corners=False)
        ra3 = 1 - self.sigmoid(crop3)
        dx3_1 = self.de3_dconv(F.interpolate(out_dx4, size=f3.shape[2:], mode='bilinear', align_corners=False))
        dx3 = dx3_1 + f3_adjusted
        dx3 = self.de3_conv1(dx3)
        dx3 = self.de3_conv2(dx3)
        ra3_exp = ra3.expand_as(dx3)
        out_dx3 = self.de3_conv3(ra3_exp * dx3) + crop3
        out_dx3 = self.fused_decoder3(out_dx3)

        # Stage 2
        crop2 = F.interpolate(pd_out, size=f2.shape[2:], mode='bilinear', align_corners=False)
        ra2 = 1 - self.sigmoid(crop2)
        dx2_1 = self.de2_dconv(F.interpolate(out_dx3, size=f2.shape[2:], mode='bilinear', align_corners=False))
        dx2 = dx2_1 + f2_adjusted
        dx2 = self.de2_conv1(dx2)
        dx2 = self.de2_conv2(dx2)
        ra2_exp = ra2.expand_as(dx2)
        out_dx2 = self.de2_conv3(ra2_exp * dx2) + crop2
        out_dx2 = self.fused_decoder2(out_dx2)

        # Stage 1
        crop1 = F.interpolate(pd_out, size=f1.shape[2:], mode='bilinear', align_corners=False)
        ra1 = 1 - self.sigmoid(crop1)
        dx1_1 = self.de1_dconv(F.interpolate(out_dx2, size=f1.shape[2:], mode='bilinear', align_corners=False))
        dx1 = dx1_1 + f1_adjusted
        dx1 = self.de1_conv1(dx1)
        dx1 = self.de1_conv2(dx1)
        ra1_exp = ra1.expand_as(dx1)
        out_dx1 = self.de1_conv3(ra1_exp * dx1) + crop1
        out_final = self.fused_decoder1(out_dx1)

        # 输出处理
        out_dx4_out = self.ra4_conv(out_dx4)
        out_dx3_out = self.ra3_conv(out_dx3)
        out_dx2_out = self.ra2_conv(out_dx2)
        out_dx1_out = self.ra1_conv(out_dx1)

        # 返回最终输出以及反向注意力层的多尺度输出
        ra_outs = (out_dx4_out, out_dx3_out, out_dx2_out, out_dx1_out)  # 添加Stage 1的输出
        return out_final, ra_outs

class CompleteNet(nn.Module):
    def __init__(self, base_channels=64, encoder_stages=4):
        super().__init__()
        self.encoder = FusionEncoder(base_channels=base_channels, stages=encoder_stages)
        self.decoder = FusionDecoder(base_channels=base_channels)
        self.final_conv = nn.Conv2d(base_channels, 1, kernel_size=1)  # 输出通道数为1

    def forward(self, x):
        bottleneck_out, skip_connections = self.encoder(x)
        decoder_out, ra_outs = self.decoder(bottleneck_out, skip_connections)
        final_out = self.final_conv(decoder_out)  # 输出形状为 [batch_size, 1, height, width]
        final_out = F.interpolate(final_out, size=(256, 256), mode='bilinear', align_corners=False)
        return final_out,ra_outs

# if __name__ == "__main__":
#     # 实例化完整模型
#     model = CompleteNet(base_channels=64)
#     dummy_input = torch.randn(1, 3, 256, 256)  # 输入尺寸：B=1, C=3, H=224, W=224
#
#     # 前向传播
#     final_out, ra_outs = model(dummy_input)
#     print("Final output shape:", final_out.shape)
#     for i, ra in enumerate(ra_outs):
#         print(f"RA output {i} shape:", ra.shape)

