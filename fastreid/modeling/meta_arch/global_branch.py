# -*- coding: UTF-8 -*-
"""
@Project ：PVDFNet
@File    ：global.py
@IDE     ：PyCharm
@Author  ：Euphoria-zy
@Description：global appearance features
@Date    ：2024/3/28 15:24
"""
import torch
import torch.nn as nn
from .weights_init import weights_init_kaiming


class GlobalBranch(nn.Module):
    def __init__(self, in_planes1, in_planes2):
        super(GlobalBranch, self).__init__()
        self.in_planes1 = in_planes1
        self.in_planes2 = in_planes2
        self.bn = nn.BatchNorm2d(self.in_planes2)
        self.relu = nn.ReLU(inplace=True)
        # self.gap = nn.AdaptiveAvgPool2d(1)
        # self.conv_model = nn.Conv2d(self.in_planes1, self.in_planes2, kernel_size=1, stride=1, padding=0,
        #                             bias=False)
        self.conv_color = nn.Conv2d(self.in_planes1, self.in_planes2, kernel_size=1, stride=1, padding=0,
                                    bias=False)
        self.conv_type = nn.Conv2d(self.in_planes1, self.in_planes2, kernel_size=1, stride=1, padding=0, bias=False)
        # self.conv_model.apply(weights_init_kaiming)
        self.conv_color.apply(weights_init_kaiming)
        self.conv_type.apply(weights_init_kaiming)

    def forward(self, base_feat):
        # 生产商特征
        # model_feat = self.conv_model(base_feat)
        # model_feat = self.bn(model_feat)
        # model_feat = self.relu(model_feat)
        # model_feat = self.gap(model_feat)  # (b, 2048, 1, 1)
        # 颜色特征
        color_feat = self.conv_color(base_feat)
        color_feat = self.bn(color_feat)
        color_feat = self.relu(color_feat)
        # color_feat = self.gap(color_feat)  # (b, 2048, 1, 1)
        # 车型特征
        type_feat = self.conv_type(base_feat)
        type_feat = self.bn(type_feat)
        type_feat = self.relu(type_feat)
        # type_feat = self.gap(type_feat)  # (b, 2048, 1, 1)
        return color_feat, type_feat  # (b, 2048, 16, 16)
