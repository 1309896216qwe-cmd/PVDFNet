# -*- coding: UTF-8 -*-
"""
@Project ：PVNet 
@File    ：attention.py
@IDE     ：PyCharm 
@Author  ：Euphoria-zy
@Description：
@Date    ：2024/4/4 9:36 
"""
import torch
import torch.nn as nn
from torch.nn.utils.weight_norm import weight_norm
from .weights_init import weights_init_kaiming, weights_init_classifier


class SPAM(nn.Module):
    def __init__(self, channel=2048, reduction=4, temp=10.0):
        super(SPAM, self).__init__()
        # 基于掩码注意力
        self.temp = temp
        self.linear1 = weight_norm(nn.Linear(channel, channel // reduction, bias=False), dim=None)
        self.ln1 = nn.LayerNorm(channel // reduction)
        self.relu1 = nn.ReLU(inplace=True)
        self.linear2 = weight_norm(nn.Linear(channel // reduction, channel, bias=False), dim=None)
        self.softmax1 = nn.Softmax(1)

        # 空间注意力
        # self.sigmoid = nn.Sigmoid()
        # self.softmax2 = nn.Softmax(-1)
        # self.conv_sp1 = nn.Conv2d(channel, channel // 2, kernel_size=(1, 1), stride=1, bias=False)
        # self.conv_sp1.apply(weights_init_kaiming)
        # self.conv_sp2 = nn.Conv2d(channel, channel // 2, kernel_size=(1, 1))
        # self.conv_sp2.apply(weights_init_kaiming)
        # self.aap = nn.AdaptiveAvgPool2d((1, 1))

        # 特征融合
        self.conv = nn.Conv2d(channel, channel // reduction, kernel_size=(1, 1), stride=1, bias=False)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.conv_light = nn.Conv2d(channel // 2, channel // reduction, kernel_size=(1, 1), stride=1, bias=False)
        self.conv_light.apply(weights_init_kaiming)
        self.conv_brand = nn.Conv2d(channel // 2, channel // reduction, kernel_size=(1, 1), stride=1, bias=False)
        self.conv_brand.apply(weights_init_kaiming)
        self.conv_window = nn.Conv2d(channel // 2, channel // reduction, kernel_size=(1, 1), stride=1, bias=False)
        self.conv_window.apply(weights_init_kaiming)

    def forward(self, mask_feat, base_feat, mask):
        """
        mask_feat:(B, N, C)
        base_feat:(B, C, H, W)
        mask:(B, N, H, W)
        """
        device = mask_feat.device
        self.to(device)
        mask_weight = self.pam(mask_feat)  # mask_weight: (B, N, 1, 1)
        mask_feat = mask_weight * mask  # (B, N, 1, 1) * (B, N, H, W) -> (B, N, H, W)
        base_feat = self.conv(base_feat)  # (B, C, H, W) -> (B, C // 4, H, W)
        mask_feat = mask_feat.sum(dim=1, keepdims=True) * base_feat  # (B, 1, H, W) * (B, C, H, W) -> (B, C, H, W)

        # 特征融合
        light_feat, brand_feat, window_feat = self.part_interaction(mask_feat, base_feat, mask)
        return light_feat, brand_feat, window_feat
        # mask_feat = mask_feat + base_feat  # (B, C, H, W)
        # local_feat = self.sam(mask_feat)  # (B, C, H, W)
        # return local_feat  # (B, C, H, W)

    def pam(self, mask_feat):
        # part attention based mask
        mask_feat = self.linear1(mask_feat)  # (B, N, C//4)
        mask_feat = self.ln1(mask_feat)  # (B, N, C//4)
        mask_feat = self.relu1(mask_feat)  # (B, N, C//4)
        mask_feat = self.linear2(mask_feat)  # (B, N, C)
        mask_feat = mask_feat.mean(2, keepdim=True)  # (B, N, 1)
        mask_feat = self.softmax1(mask_feat * self.temp)
        mask_feat = mask_feat.unsqueeze(-1)
        return mask_feat

    # def sam(self, feat):
    #     # Spatial Self-Attention
    #     B, C, H, W = feat.shape
    #     spatial_s = self.conv_sp1(feat)  # (B, C//2, H, W)
    #     spatial_s = spatial_s.reshape(B, C // 2, -1)  # (B, C//2, H*W)
    #
    #     spatial_c = self.conv_sp2(feat)  # (B, C//2, H, W)
    #     spatial_c = self.aap(spatial_c)  # (B, C//2, 1, 1)
    #     spatial_c = spatial_c.permute(0, 2, 3, 1).reshape(B, 1, C // 2)  # (B, 1, C//2)
    #     spatial_c = self.softmax2(spatial_c)  # (B, 1, C//2)
    #
    #     spatial_sc = torch.matmul(spatial_c, spatial_s)  # (B, 1, C//2) * (B, C//2, H*W) -> (B, 1, H*W)
    #     spatial_weight = self.sigmoid(spatial_sc.reshape(B, 1, H, W))  # (B, 1, H, W)
    #     spatial_out = spatial_weight * feat  # (B, 1, H, W) * (B, C, H, W) -> (B, C, H, W)
    #     return spatial_out  # (B, C, H, W)

    def part_interaction(self, mask_feat, base_feat, mask):
        """
        @param mask_feat: B, C, H, W
        @param base_feat: B, C, H, W
        @param mask: B, N, H, W
        @return: light_feat: B, C, 1, 1
        @return: brand_feat: B, C, 1, 1
        @return: window_feat: B, C, 1, 1
        """
        light_mask = mask[:, 0, :, :].unsqueeze(1)  # (B, 1, H, W)
        brand_mask = mask[:, 1, :, :].unsqueeze(1)  # (B, 1, H, W)
        window_mask = mask[:, 2, :, :].unsqueeze(1)  # (B, 1, H, W)

        light_feat = mask_feat * light_mask + base_feat * (1 - light_mask)
        light_feat = self.gap(light_feat)
        brand_feat = mask_feat * brand_mask + base_feat * (1 - brand_mask)
        brand_feat = self.gap(brand_feat)
        window_feat = mask_feat * window_mask + base_feat * (1 - window_mask)
        window_feat = self.gap(window_feat)

        feat1 = brand_feat + window_feat  # (B, C, 1, 1)
        feat1 = torch.cat([light_feat, feat1], dim=1)  # (B, 2C, 1, 1)
        feat1 = self.conv_light(feat1)  # (B, C, 1, 1)
        feat1 = feat1 + light_feat  # (B, C, 1, 1)

        feat2 = light_feat + window_feat  # (B, C, 1, 1)
        feat2 = torch.cat([feat2, brand_feat], dim=1)  # (B, 2C, 1, 1)
        feat2 = self.conv_brand(feat2)  # (B, C, 1, 1)
        feat2 = feat2 + brand_feat  # (B, C, 1, 1)

        feat3 = light_feat + brand_feat  # (B, C, 1, 1)
        feat3 = torch.cat([feat3, window_feat], dim=1)  # (B, 2C, 1, 1)
        feat3 = self.conv_window(feat3)  # (B, C, 1, 1)
        feat3 = feat3 + window_feat  # (B, C, 1, 1)

        return feat1, feat2, feat3  # (B, C, 1, 1)
