"""
@FileName：baseline_neck.py\n
@Description：reduce dimension and Reduce the interaction of margin loss and classification loss\n
@Author：Euphoria-zy\n
@Time：2024/4/20 14:05\n
"""
import torch
import torch.nn as nn


class BaselineNeck(nn.Module):
    def __init__(self, input_channel, output_channel):
        super(BaselineNeck, self).__init__()
        self.input_channel = input_channel
        self.output_channel = output_channel
        self.conv = nn.Conv2d(self.input_channel, self.output_channel, kernel_size=(1, 1), stride=1, padding=0,
                              bias=False)
        self.bn = nn.BatchNorm2d(self.output_channel)
        self.relu = nn.ReLU(inplace=True)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, base_feat):
        device = base_feat.device
        self.to(device)
        base_feat = self.conv(base_feat)
        base_feat = self.bn(base_feat)
        base_feat = self.relu(base_feat)
        base_feat = self.gap(base_feat)
        base_feat = base_feat.view(base_feat.shape[0], -1)
        return base_feat
