# -*- coding: UTF-8 -*-
"""
@Project ：PVNet
@File    ：discriminative.py
@IDE     ：PyCharm
@Author  ：Euphoria-zy
@Description：fine-gained features
@Date    ：2024/4/9 21:19
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .weights_init import weights_init_kaiming


class SAFM(nn.Module):
    def __init__(self, input_channel=2048):
        super(SAFM, self).__init__()
        self.input_channel = input_channel
        self.block1 = fine_gained(self.input_channel)
        self.block2 = fine_gained(self.input_channel)
        self.block3 = fine_gained(self.input_channel)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, global_feat):
        """
        :param global_feat: (B, C, H, W)
        :rtype: f1_feat: (B, C, H//8, W//8)
        :rtype: f2_feat: (B, C, H//8, W//8)
        :rtype: f3_feat: (B, C, H//8, W//8)
        """
        # stage1
        s1_input = global_feat  # (B, C, H, W)
        # input of stage2
        s1_m, s1_1_a = self.block1(s1_input)  # (B, C, H//2, W//2 )
        s1_m, s1_2_a = self.block2(s1_m)  # (B, C, H//4, W//4 )
        s1_m, s1_3_a = self.block3(s1_m)  # (B, C, H//8, W//8 )
        s2_input = s1_3_a.clone()
        # up sampling
        s2_input = F.interpolate(s2_input, scale_factor=4, mode='bilinear', align_corners=False)
        # stage2
        s2_input = s1_1_a + s2_input  # (B, C, H//2, W//2 )
        # input of stage3
        s2_m, s2_2_a = self.block2(s2_input)  # (B, C, H//4, W//4 )
        s2_m, s2_3_a = self.block3(s2_m)  # (B, C, H//8, W//8 )
        s3_input = s2_3_a.clone()
        # up sampling
        s3_input = F.interpolate(s3_input, scale_factor=2, mode='bilinear', align_corners=False)
        # stage3
        s3_input = s1_2_a + s2_2_a + s3_input
        s3_m, s3_3_a = self.block3(s3_input)         # (B, C, H//8, W//8 )
        f1_feat = self.gap(s1_m + s1_3_a)
        f2_feat = self.gap(s2_m + s2_3_a)
        f3_feat = self.gap(s3_m + s3_3_a)
        return f1_feat, f2_feat, f3_feat  # (B, C, 1, 1)


class fine_gained(nn.Module):
    def __init__(self, input_channel):
        super(fine_gained, self).__init__()
        self.input_channel = input_channel
        self.bn = nn.BatchNorm2d(self.input_channel)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, feat):
        """
        feat: (B, C, H, W)
        :rtype: (B, C, H // 2, W// 2)
        """
        # conv-drop_block-bn-relu-gap
        device = feat.device
        self.to(device)
        gmp = nn.AdaptiveMaxPool2d(feat.shape[2] // 2)
        feat1 = gmp(feat)                              # (B, C, H // 2, W // 2)
        feat1 = self.bn(feat1)
        feat1 = self.relu(feat1)

        feat2 = self.drop_block(feat)
        gap = nn.AdaptiveAvgPool2d(feat.shape[2] // 2)
        feat2 = gap(feat2)                              # (B, C, H // 2, W // 2)
        feat2 = self.bn(feat2)
        feat2 = self.relu(feat2)
        return feat1, feat2   # max: (B, C, H // 2, W // 2) avg: (B, C, H // 2, W // 2)

    def drop_block(self, feat):
        """
        :description # drop high activated regions
        :param feat:
        :return: mask_feat of remove high activate region
        """
        B, C, H, W = feat.shape
        origin = feat.clone()  # (B, C, H, W)
        feat = torch.abs(feat)  # (B, C, H, W)
        feat = torch.sum(feat, dim=1)  # (B, H, W)
        feat = torch.mean(feat, dim=2)  # (B, H)
        _, high_index = torch.max(feat, dim=1)  # (B, )
        for b in range(B):
            origin[b, :, high_index[b], :] = 0
        return origin
