# -*- coding: UTF-8 -*-
"""
@Project ：PVDFNet
@File    ：global_appearance_transformer.py
@IDE     ：PyCharm
@Author  ：Euphoria-zy
@Description：global appearance transformer
@Date    ：2024/4/29 15:24
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .weights_init import weights_init_kaiming
from torch.nn.utils.weight_norm import weight_norm


def reshapeTensor(feat):
    return feat.view(feat.shape[0], -1)


def getPositionEncode(num_position, d_model):
    def cal_angle(position, h_index):
        return position / np.power(10000, 2 * (h_index // 2) / d_model)

    def get_position_vec(position):
        return [cal_angle(position, hi_dj) for hi_dj in range(d_model)]

    sinuoid_table = np.array([get_position_vec(pos_i) for pos_i in range(num_position)])
    sinuoid_table[:, 0::2] = np.sin(sinuoid_table[:, 0::2])
    sinuoid_table[:, 1::2] = np.cos(sinuoid_table[:, 1::2])
    return torch.Tensor(sinuoid_table)


class GlobalAppearanceTransformer(nn.Module):
    def __init__(self, inputChannel1=2048, outputChannel=256, d_model=256, d_fff=512):
        super(GlobalAppearanceTransformer, self).__init__()
        # 降维
        self.input_channel1 = inputChannel1
        self.output_channel = outputChannel
        # 对stage4特征降维
        self.conv1 = nn.Conv2d(self.input_channel1, self.output_channel, kernel_size=1, padding=0, stride=1, bias=False)
        self.conv1.apply(weights_init_kaiming)
        self.bn = nn.BatchNorm2d(self.output_channel)
        self.relu = nn.ReLU(inplace=True)
        # # 对stage2特征降维
        # self.conv2 = nn.Conv2d(self.input_channel2, self.output_channel, kernel_size=1, padding=0, stride=1, bias=False)
        # self.conv2.apply(weights_init_kaiming)
        # self.conv3 = nn.Conv2d(self.output_channel, self.input_channel1, kernel_size=1, padding=0, stride=1, bias=False)
        # self.conv3.apply(weights_init_kaiming)
        self.gap1 = nn.AdaptiveAvgPool2d(1)
        self.gap2 = nn.AdaptiveAvgPool2d(16)
        self.src_feat_size = self.output_channel  # 对应通道
        self.d_model = d_model  # 对应h * w
        self.d_fff = d_fff
        # 特征编码
        # self.src_embed = nn.Embedding(self.src_feat_size, self.d_model)
        # 位置编码
        # self.pos_embedding = nn.Embedding.from_pretrained(getPositionEncode(self.src_feat_size, self.d_model),
        #                                                   freeze=True)
        self.pos_embedding = getPositionEncode(self.src_feat_size, self.d_model)
        # cross-attention
        self.attention = CrossAttention(self.src_feat_size, self.d_model, self.d_model)
        # Add & Norm
        self.norm = AddNorm(self.d_model)
        self.fnn = PositionWiseFFN(self.d_model, self.d_fff, self.d_model)

    def forward(self, base_feat):
        """
        @param query_feat: (B, 2048, 16, 16) -> (B, 256, 16, 16) -> (B, 256, 1, 1) -> (B, 256)
        @param base_feat: (B, C, H, W) 512x32x32 -> 256x32x32(base_feat) -> 256x16x16
        Q: query_feat: global feature vector
        K: base_feat + position
        V: base_feat: stage1 feat
        """
        device = base_feat.device
        self.to(device)
        base_feat = self.conv1(base_feat)  # (B, 2048, 16, 16) -> (B, 256, 16, 16) -> (B, 512, 1, 1) -> (B, 512)
        base_feat = self.bn(base_feat)
        base_feat = self.relu(base_feat)

        # Q
        feature_vector = self.gap1(base_feat)  # batch, dim_q, 1, 1
        feature_vector = reshapeTensor(feature_vector)  # batch, dim_q
        # K
        global_feat = base_feat
        B, C, H, W = global_feat.shape
        global_feat = global_feat.view(global_feat.shape[0], global_feat.shape[1], -1)  # batch, C, H*W
        # 特征编码
        # feat_embed = self.src_embed(base_feat)  # batch, dim_q, dim_k
        # 位置编码
        pos_embed = self.pos_embedding  # batch, dim_q, dim_k
        pos_embed = pos_embed.cuda()
        enc_inputs = global_feat + pos_embed
        # encoder output
        residual1 = global_feat
        enc_outputs = self.attention(feature_vector, enc_inputs, global_feat)
        # Add & Norm
        enc_outputs = self.norm(enc_outputs, residual1)
        # FNN
        residual2 = enc_outputs
        enc_outputs = self.fnn(enc_outputs)
        # Add & Norm
        enc_outputs = self.norm(enc_outputs, residual2)
        enc_outputs = enc_outputs.view(B, C, H, W)
        return enc_outputs  # batch, 256, 16, 16


class CrossAttention(nn.Module):
    def __init__(self, dim_q, dim_k, dim_v):
        super(CrossAttention, self).__init__()
        self.dim_q = dim_q
        self.dim_k = dim_k
        self.dim_v = dim_v

        # 定义线性变换函数
        self.linear_q = weight_norm(nn.Linear(dim_q, dim_q, bias=False))
        self.linear_k = weight_norm(nn.Linear(dim_q, dim_q, bias=False))
        self.linear_v = weight_norm(nn.Linear(dim_q, dim_q, bias=False))
        self._norm_fact = 1 / math.sqrt(dim_q)

    def forward(self, input_Q, input_K, input_V):
        # x: batch, n, dim_q
        # 根据文本获得相应的维度

        batch, n = input_Q.shape  # batch, dim_q
        input_Q = self.linear_q(input_Q)  # batch, dim_q
        input_Q = input_Q.unsqueeze(1)
        input_Q = input_Q.repeat(1, self.dim_k, 1)  # batch, dim_k, dim_q
        input_K = input_K.permute(0, 2, 1)  # batch, dim_k, dim_q
        input_V = input_V.permute(0, 2, 1)  # batch, dim_k, dim_q

        input_K = self.linear_k(input_K)  # batch, dim_k, dim_q
        input_V = self.linear_v(input_V)  # batch, dim_k, dim_q

        # q*k的转置 并*开根号后的dk
        dist = torch.bmm(input_Q, input_K.transpose(1, 2)) * self._norm_fact  # batch, dim_k, dim_k
        # 归一化获得attention的相关系数
        dist = torch.softmax(dist, dim=-1)  # batch, dim_k, dim_k
        # attention系数和v相乘，获得最终的得分
        att = torch.bmm(dist, input_V)  # batch, dim_k, dim_q
        att = att.permute(0, 2, 1)
        return att


class PositionWiseFFN(nn.Module):
    """基于位置的前馈网络"""

    def __init__(self, ffn_num_input, ffn_num_hiddens, ffn_num_outputs):
        super(PositionWiseFFN, self).__init__()
        self.dense1 = weight_norm(nn.Linear(ffn_num_input, ffn_num_hiddens))
        self.relu = nn.ReLU()
        self.dense2 = weight_norm(nn.Linear(ffn_num_hiddens, ffn_num_outputs))

    def forward(self, X):
        return self.dense2(self.relu(self.dense1(X)))


class AddNorm(nn.Module):
    """残差连接和层归一化"""

    def __init__(self, normalized_shape):
        super(AddNorm, self).__init__()
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, X, Y):
        return self.ln(X + Y)
