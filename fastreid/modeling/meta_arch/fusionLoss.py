# -*- coding: UTF-8 -*-
"""
@File    ：fixedLoss.py.py
@Author  ：Euphoria-zy
@Description：
@Date    ：2024/4/1 20:54
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import math
import pdb
from fastreid.modeling.losses.triplet_loss import hard_example_mining


def normalize(x, axis=-1):
    """Normalizing to unit length along the specified dimension.
    Args:
      x: pytorch Variable
    Returns:
      x: pytorch Variable, same shape as input
    """
    x = 1. * x / (torch.norm(x, 2, axis, keepdim=True).expand_as(x) + 1e-12)
    return x


def euclidean_dist(x, y):
    """
    Args:
      x: pytorch Variable, with shape [m, d]
      y: pytorch Variable, with shape [n, d]
    Returns:
      dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist.addmm_(x, y.t(), beta=1, alpha=-2)
    dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
    return dist


def normalize_rank(x, axis=-1):
    """Normalizing to unit length along the specified dimension.
    Args:
      x: pytorch Variable
    Returns:
      x: pytorch Variable, same shape as input
    """
    x = 1. * x / (torch.norm(x, 2, axis, keepdim=True).expand_as(x) + 1e-12)
    return x


def euclidean_dist_rank(x, y):
    """
    Args:
      x: pytorch Variable, with shape [m, d]
      y: pytorch Variable, with shape [n, d]
    Returns:
      dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist.addmm_(x, y.t(), beta=1, alpha=-2)
    dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
    return dist


# 利用全局外观特征距离增大负样本样本之间的距离
def rank_list_loss(dist_mat, dist_mat_con, labels, margin, alpha, tval):
    """
    Args:
      :param tval: hyper-parameter
      :param alpha: the bottom of the negative samples
      :param margin: the distance between positive samples and negative samples
      :param dist_mat: pytorch Variable, pair wise distance between samples, shape [N, N]
      :param labels: pytorch LongTensor, with shape [N]
      :param dist_mat_con: Features used to constrain global features
    """
    assert len(dist_mat.size()) == 2
    assert dist_mat.size(0) == dist_mat.size(1)
    N = dist_mat.size(0)

    total_loss = 0.0

    for ind in range(N):
        is_pos = labels.eq(labels[ind])  # 相等
        is_pos[ind] = 0  # 不考虑当前位置(0-False, 1-True)
        is_neg = labels.ne(labels[ind])  # 不相等

        dist_ap = dist_mat[ind][is_pos]  # 相似的样本——正样本之间的距离
        dist_an = dist_mat[ind][is_neg]  # 不相似的样本——负样本之间的距离

        dist_ap_other = dist_mat_con[ind][is_pos]  # 相似样本的特征距离
        dist_an_other = dist_mat_con[ind][is_neg]  # 不相似样本的特征距离

        # loss of positive sample
        # torch.clamp将张量限制在某个范围内，如果元素小于min则设为min,即将元素限制在[0, 正无穷]
        # d_ij - l
        ap_is_pos = torch.clamp(torch.add(dist_ap, margin - alpha), min=0.0)
        # ap_other_weight = torch.exp(tval * (-1 / (dist_ap_other + 1e-5)))
        ap_pos_num = ap_is_pos.size(0) + 1e-5
        # ap_pos_val_sum = torch.sum(ap_is_pos * ap_other_weight)
        ap_pos_val_sum = torch.sum(ap_is_pos)
        # the mean of distance between anchor and positive sample
        loss_ap = torch.div(ap_pos_val_sum, ap_pos_num)

        # 小于上界alpha的负样本
        an_is_pos = torch.lt(dist_an, alpha)
        # 负样本小于上界alpha的特征距离
        an_less_alpha = dist_an[an_is_pos]
        # d_ij^at，小于上界alpha的全局外观特征距离
        weight_less_alpha = dist_an_other[an_is_pos]
        # 负样本距离
        an_weight = torch.exp(tval * (-(weight_less_alpha + 1e-5)))
        an_pos_num = an_is_pos.size(0) + 1e-5
        # u-d_ij
        an_dist_lm = alpha - an_less_alpha
        # mul进行逐元素乘法操作
        an_ln_sum = torch.sum(torch.mul(an_dist_lm, an_weight))
        loss_an = torch.div(an_ln_sum, an_pos_num)

        total_loss = total_loss + loss_ap + loss_an
    # 计算平均损失
    total_loss = total_loss * 1.0 / N

    return total_loss


# margin loss
def pairwise_constraint_loss(dist_mat, labels, margin, alpha, tval):
    assert len(dist_mat.size()) == 2
    assert dist_mat.size(0) == dist_mat.size(1)
    N = dist_mat.size(0)

    total_loss = 0.0

    for ind in range(N):
        is_pos = labels.eq(labels[ind])  # 相等
        is_pos[ind] = 0  # 不考虑当前位置(0-False, 1-True)
        is_neg = labels.ne(labels[ind])  # 不相等

        dist_ap = dist_mat[ind][is_pos]  # 相似的样本——正样本之间的距离, 只取出is_pos为true的位置
        dist_an = dist_mat[ind][is_neg]  # 不相似的样本——负样本之间的距离， 只取出is_neg为true的位置

        # loss of positive sample
        # torch.clamp将张量限制在某个范围内，如果元素小于min则设为min,即将元素限制在[0, 正无穷]
        # d_ij - l
        ap_is_pos = torch.clamp(torch.add(dist_ap, margin - alpha), min=0.0)
        # ap_other_weight = torch.exp(tval * (-1 / (dist_ap_other + 1e-5)))
        ap_pos_num = ap_is_pos.size(0) + 1e-5
        # ap_pos_val_sum = torch.sum(ap_is_pos * ap_other_weight)
        ap_pos_val_sum = torch.sum(ap_is_pos)
        # the mean of distance between anchor and positive sample
        loss_ap = torch.div(ap_pos_val_sum, ap_pos_num)

        # 小于上界alpha的负样本
        an_is_pos = torch.lt(dist_an, alpha)
        # 负样本小于上界alpha的特征距离
        an_less_alpha = dist_an[an_is_pos]
        an_pos_num = an_is_pos.size(0) + 1e-5
        # u-d_ij
        an_dist_lm = alpha - an_less_alpha
        # mul进行逐元素乘法操作
        an_ln_sum = torch.sum(an_dist_lm)
        loss_an = torch.div(an_ln_sum, an_pos_num)

        total_loss = total_loss + loss_ap + loss_an
    # 计算平均损失
    total_loss = total_loss * 1.0 / N
    # total_loss1 = pairwise_loss(dist_mat, labels, margin, alpha, tval)
    # print("total_loss: ", total_loss.item(), "  total_loss1: ", total_loss1.item())
    return total_loss


def pairwise_loss(dist_mat, labels, margin, alpha, tval):
    assert len(dist_mat.size()) == 2
    assert dist_mat.size(0) == dist_mat.size(1)
    N = dist_mat.size(0)
    is_pos = labels.view(N, 1).expand(N, N).eq(labels.view(N, 1).expand(N, N).t())
    is_neg = labels.view(N, 1).expand(N, N).ne(labels.view(N, 1).expand(N, N).t())
    index = torch.arange(N)
    is_pos[index, index] = 0  # 对角元素，即本身设为0，不考虑自身
    is_pos_flat = is_pos.view(-1)
    is_neg_flat = is_neg.view(-1)
    dist_mat_flat = dist_mat.view(-1)
    dist_ap = dist_mat_flat[is_pos_flat].view(N, -1)
    dist_an = dist_mat_flat[is_neg_flat].view(N, -1)

    ap_is_pos = torch.clamp(torch.add(dist_ap, margin - alpha), min=0.0)
    # ap_pos_num = (ap_is_pos != 0).sum(dim=1) + 1e-5
    ap_pos_num = torch.full((N,), ap_is_pos.size(1), dtype=torch.float32) + 1e-5
    ap_pos_num = ap_pos_num.cuda()
    ap_pos_val_sum = torch.sum(ap_is_pos, dim=1)
    loss_ap = torch.sum(torch.div(ap_pos_val_sum, ap_pos_num), dim=0)

    # 小于上界alpha的负样本
    an_is_pos = torch.clamp(torch.add(dist_an, -alpha), max=0.0)
    an_is_pos = an_is_pos * (-1)
    # 负样本小于上界alpha的特征距离
    # an_pos_num = (an_is_pos != 0).sum(dim=1) + 1e-5
    an_pos_num = torch.full((N,), an_is_pos.size(1), dtype=torch.float32) + 1e-5
    an_pos_num = an_pos_num.cuda()
    an_pos_val_sum = torch.sum(an_is_pos, dim=1)
    loss_an = torch.sum(torch.div(an_pos_val_sum, an_pos_num), dim=0)

    total_loss = (loss_ap + loss_an) * 1.0 / N
    return total_loss


def consistency_dist(feat1, feat2, part_score1, part_score2, split=0):
    """
    :param1 torch.Tensor feat1: [B1, part_num, C]
    :param2 torch.Tensor feat2: [B2, part_num, C]
    :param3 torch.Tensor part_score1: [B1, part_num]
    :param4 torch.Tensor part_score2: [B2, part_num]
    :return: consistency distance. [B1, B2]
    """

    B, N, C = feat1.shape
    dist_mat = 0.0
    consistency_score = 0.0
    for i in range(N):
        parse_feat1 = feat1[:, i, :]  # (B, C) # 第i个part的特征
        parse_feat2 = feat2[:, i, :]  # (B, C) # 第i个part的特征
        # 矩阵乘法：计算第i个part的一致性分数

        consistency_i_score = torch.mm(part_score1[:, i].view(-1, 1), part_score2[:, i].view(1, -1)).to(
            torch.float32)  # (B, 1) * (1, B) -> (B, B)
        consistency_score += consistency_i_score
        # 计算P和Q之间的共同可见距离
        dist_mat += euclidean_dist(parse_feat1,
                                   parse_feat2).sqrt() * consistency_i_score

    return dist_mat / consistency_score


class Global_Loss(object):
    def __init__(self, margin=0.7, alpha=1, tval=1.0):
        self.margin = margin
        self.alpha = alpha
        self.tval = tval

    def __call__(self, global_feat, labels, color_feat, type_feat, model_feat=None, normalize_feature=True):
        # 对特征在第一维度归一化处理
        if normalize_feature:
            global_feat = normalize_rank(global_feat, axis=-1)
            if model_feat is not None:
                model_feat = normalize_rank(model_feat, axis=-1)
            color_feat = normalize_rank(color_feat, axis=-1)
            type_feat = normalize_rank(type_feat, axis=-1)
        # 全局特征距离
        dist_mat = euclidean_dist(global_feat, global_feat)
        # 局部特征距离融合
        if model_feat is not None:
            dist_mat_app = (euclidean_dist(color_feat, color_feat)
                            + euclidean_dist(type_feat, type_feat)
                            + euclidean_dist(model_feat, model_feat)) / 3
        else:
            dist_mat_app = (euclidean_dist(color_feat, color_feat)
                            + euclidean_dist(type_feat, type_feat)) / 2

        loss = rank_list_loss(dist_mat, dist_mat_app, labels, self.margin, self.alpha, self.tval)

        return loss


class Constraint_Loss(object):
    def __init__(self, margin=0.7, alpha=1, tval=1.0):
        self.margin = margin
        self.alpha = alpha
        self.tval = tval

    def __call__(self, global_feat, labels, constraint_feat, normalize_feature=True):
        # 对特征在第一维度归一化处理
        if normalize_feature:
            global_feat = normalize_rank(global_feat, axis=-1)
            constraint_feat = normalize_rank(constraint_feat, axis=-1)

        # 全局特征距离
        dist_mat = euclidean_dist(global_feat, global_feat)
        # 约束特征距离
        dist_mat_con = euclidean_dist(constraint_feat, constraint_feat)

        loss = rank_list_loss(dist_mat, dist_mat_con, labels, self.margin, self.alpha, self.tval)
        return loss


class PairWiseConstraintLoss(object):
    def __init__(self, margin=0.7, alpha=1.0, tval=1.0):
        self.margin = margin
        self.alpha = alpha
        self.tval = tval

    def __call__(self, global_feat, labels, normalize_feature=True):
        # 对特征在第一维度归一化处理
        if normalize_feature:
            global_feat = normalize_rank(global_feat, axis=-1)

        # 全局特征距离
        dist_mat = euclidean_dist(global_feat, global_feat)

        loss = pairwise_loss(dist_mat, labels, self.margin, self.alpha, self.tval)
        return loss


# 部件一致性评估损失函数
class Part_Consistency_Loss(object):
    def __init__(self, margin=0.7):
        self.margin = margin
        if margin is not None:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        else:
            self.ranking_loss = nn.SoftMarginLoss()

    def __call__(self, part_feat, labels, part_score, normalize_feature=True):
        # 对特征在第一维度归一化处理
        if normalize_feature:
            part_feat = normalize_rank(part_feat, axis=-1)

        # 一致性评估特征距离
        con_dist = consistency_dist(part_feat, part_feat, part_score, part_score)
        N = con_dist.shape[0]
        # shape [N, N]
        is_pos = labels.expand(N, N).eq(labels.expand(N, N).t())
        is_neg = labels.expand(N, N).ne(labels.expand(N, N).t())
        dist_ap, dist_an = hard_example_mining(con_dist, is_pos, is_neg)
        y = dist_an.new().resize_as_(dist_an).fill_(1)  # 创建一个新张量与dist_an相同，所有元素置为1
        if self.margin is not None:
            loss = self.ranking_loss(dist_an, dist_ap, y)
        else:
            loss = self.ranking_loss(dist_an - dist_ap, y)

        return loss


# 多分类focal loss，平衡难分样本和易分样本的损失,缩小类内差异
class MultiClassFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(MultiClassFocalLoss, self).__init__()
        self.alpha = alpha  # 平衡正负样本数量
        self.gamma = gamma
        self.reduction = reduction
        self.eps = 1e-8  # 添加一个小值防止log(0)

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')  # ce_loss = -log(pt)
        pt = torch.exp(-ce_loss)  # exp(-ce_loss) = pt
        # alpha对正样本损失进行放缩,解决由于正负样本数量不平衡带来的差异，(1-pt)代表学习标签对应的难度, gamma对距离进行放缩
        F_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            loss = F_loss.mean()
        elif self.reduction == 'sum':
            loss = F_loss.sum()
        else:  # 'none'
            loss = F_loss

        return loss


# label smooth: 平滑和正则化样本分布以减少样本分布之间的差异
class CrossEntropyLabelSmooth(nn.Module):
    """Focal loss with label smoothing regularizer.
    Reference:
    Szegedy et al. Rethinking the Inception Architecture for Computer Vision. CVPR 2016.
    Equation: y = (1 - epsilon) * y + epsilon / K.
    Weight: alpha * (1-pt)**gamma
    Args:
        num_classes (int): number of classes.
        epsilon (float): weight. default 0.1
    """

    def __init__(self, num_classes, epsilon=0.1, use_gpu=True):
        super(CrossEntropyLabelSmooth, self).__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.use_gpu = use_gpu
        self.logsoftmax = nn.LogSoftmax(dim=1)  # 交叉熵函数值

    def forward(self, inputs, targets):
        """
        Args:
            inputs: prediction matrix (before softmax) with shape (batch_size, num_classes)
            targets: ground truth labels with shape (num_classes)
        """
        log_probs = self.logsoftmax(inputs)  # norma
        targets = torch.zeros(log_probs.size()).scatter_(1, targets.unsqueeze(1).data.cpu(), 1)  # 将targets转为one-hot形式
        if self.use_gpu:
            targets = targets.cuda()
        # qi = (1 - epsilon) + epsilon / N;     target = 1
        # qi = epsilon / N; target = 0
        targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
        loss = (- targets * log_probs).mean(0).sum()
        return loss


class FocalLossWithLabelSmooth(nn.Module):
    def __init__(self, num_classes, alpha=0.25, gamma=2.0, epsilon=0.1, use_gpu=True, reduction='mean'):
        super(FocalLossWithLabelSmooth, self).__init__()
        self.alpha = alpha  # alpha 样本损失放缩
        self.gamma = gamma  # gamma 损失距离放缩
        self.reduction = reduction  # loss返回格式
        self.num_classes = num_classes  # 类别
        self.epsilon = epsilon  # parameters of label smooth
        self.use_gpu = use_gpu
        self.softmax = nn.Softmax(dim=1)  # softmax分类器
        self.logsoftmax = nn.LogSoftmax(dim=1)  # 交叉熵函数值

    def forward(self, inputs, targets):
        """
        Args:
            inputs: prediction matrix (before softmax) with shape (batch_size, num_classes)
            targets: ground truth labels with shape (num_classes)
        """
        # alpha对正样本损失进行放缩,解决由于正负样本数量不平衡带来的差异，(1-pt)代表学习标签对应的难度, gamma对距离进行放缩
        log_probs = self.logsoftmax(inputs)  # 每一个类别的概率损失
        targets = torch.zeros(log_probs.size()).scatter_(1, targets.unsqueeze(1).data.cpu(), 1)  # 将targets转为one-hot形式
        if self.use_gpu:
            targets = targets.cuda()
        loss_ce = torch.mul(log_probs, targets)
        pt = torch.exp(loss_ce)
        focal_loss_weight = self.alpha * (1 - pt) ** self.gamma
        focal_loss_weight[targets == 0] = 1.0
        # HPGN[65]， 标签平滑技术
        # qi = (1 - epsilon) + epsilon / N;     target = 1
        # qi = epsilon / N; target = 0
        targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
        loss = (- targets * log_probs * focal_loss_weight)

        if self.reduction == 'mean':
            loss = loss.sum(dim=1)
            loss = loss.mean(0)
        elif self.reduction == 'sum':
            loss = loss.sum(dim=1)
            loss = loss.sum()
        else:  # 'none'
            loss = loss
        return loss


class FocalLossWithLabelSmooth2(nn.Module):
    def __init__(self, num_classes, alpha=0.25, gamma=2.0, epsilon=0.1, use_gpu=True, reduction='mean'):
        super(FocalLossWithLabelSmooth2, self).__init__()
        self.alpha = alpha  # alpha 样本损失放缩
        self.gamma = gamma  # gamma 损失距离放缩
        self.reduction = reduction  # loss返回格式
        self.num_classes = num_classes  # 类别
        self.epsilon = epsilon  # parameters of label smooth
        self.use_gpu = use_gpu
        self.softmax = nn.Softmax(dim=1)  # softmax分类器
        self.logsoftmax = nn.LogSoftmax(dim=1)  # 交叉熵函数值

    def forward(self, inputs, targets):
        """
        Args:
            inputs: prediction matrix (before softmax) with shape (batch_size, num_classes)
            targets: ground truth labels with shape (num_classes)
        """
        # alpha对正样本损失进行放缩,解决由于正负样本数量不平衡带来的差异，(1-pt)代表学习标签对应的难度, gamma对距离进行放缩
        log_probs = self.softmax(inputs)  # 每一个类别的概率损失
        targets = torch.zeros(log_probs.size()).scatter_(1, targets.unsqueeze(1).data.cpu(), 1)  # 将targets转为one-hot形式
        if self.use_gpu:
            targets = targets.cuda()
        pt = log_probs + 1e-7
        focal_loss_weight = (self.alpha * (1 - pt) ** self.gamma * torch.log(pt) * targets
                             + (1 - self.alpha) * pt ** self.gamma * torch.log(1-pt) * (1-targets))
        # HPGN[65]， 标签平滑技术
        # qi = (1 - epsilon) + epsilon / N;     target = 1
        # qi = epsilon / N; target = 0
        targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
        loss = (- targets * focal_loss_weight)

        if self.reduction == 'mean':
            loss = loss.sum(dim=1)
            loss = loss.mean(0)
        elif self.reduction == 'sum':
            loss = loss.sum(dim=1)
            loss = loss.sum()
        else:  # 'none'
            loss = loss
        return loss
