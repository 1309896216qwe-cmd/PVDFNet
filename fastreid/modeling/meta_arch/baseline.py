# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
定义损失函数
"""
import logging

import numpy as np
import torch
from torch import nn

from fastreid.layers import *
from fastreid.modeling.backbones import build_backbone
from fastreid.modeling.heads import build_heads
from .attention import SPAM
from .attention3 import SPAM3
from .attention2 import SPAM2
from .baseline_neck import BaselineNeck
from .build import META_ARCH_REGISTRY
from .discriminative import SAFM
from .fusionLoss import PairWiseConstraintLoss, MultiClassFocalLoss, FocalLossWithLabelSmooth, FocalLossWithLabelSmooth2
from .global_appearance_transformer import GlobalAppearanceTransformer
from .global_branch import GlobalBranch
from ..losses import pairwise_circleloss, pairwise_cosface
from ..losses.cross_entroy_loss import CrossEntropyLoss
from ..losses.metric_loss import TripletLoss
from ...config import configurable
from ...layers import any_softmax

logger = logging.getLogger('fastreid.visualize_result')


@META_ARCH_REGISTRY.register()
class Baseline(nn.Module):
    """
    Baseline architecture. Any models that contains the following two components:
    1. Per-image feature extraction (aka backbone)
    2. Per-image feature aggregation and loss computation
    """

    @configurable
    def __init__(
            self,
            *,
            backbone,
            head,
            cfg,
            num_classes,
            num_models,
            num_colors,
            num_types,
            use_global,
            use_global_transformer,
            use_spam,
            use_safm,
            tri_loss,
            rank_list_loss,
            use_cross_entropy_loss,
            use_focal_loss,
            alpha,
            beta,
            gamma,
            rho,
            pixel_mean,
            pixel_std,
            loss_kwargs=None
    ):
        """
        NOTE: this interface is experimental.

        Args:
            backbone:
            heads:
            pixel_mean:
            pixel_std:
        """
        super().__init__()
        # backbone
        self.backbone = backbone
        self._cfg = cfg
        # head
        self.heads = head
        self.num_classes = num_classes
        self.num_models = num_models
        self.num_colors = num_colors
        self.num_types = num_types
        # 是否使用global模块
        self.use_global = use_global
        # 是否使用global transformer模块
        self.use_global_transformer = use_global_transformer
        # 是否使用spam模块
        self.use_spam = use_spam
        # 是否使用safm模块
        self.use_safm = use_safm
        self.tri_loss = tri_loss
        self.rank_list_loss = rank_list_loss
        self.use_cross_entropy_loss = use_cross_entropy_loss
        self.use_focal_loss = use_focal_loss
        self.in_planes1 = 2048
        self.in_planes2 = 2048
        self.in_planes3 = 1024
        self.in_planes4 = 512
        self.in_planes5 = 256
        self.alpha = alpha  # att cls loss
        self.beta = beta  # reid cls loss
        self.gamma = gamma  # reid margin loss
        self.rho = rho  # att cls loss and margin loss weight
        self.veri_776 = True
        self.veri_wild = False
        self.vehicle_id = False
        if self.veri_776 or self.vehicle_id:
            self.divide_num = 2
        else:
            self.divide_num = 3
        # global parameters
        if self.use_global:
            #                   (cam,  view, time, model, color, type)
            # VeRi特征数量：      (20,     5,  1,    1,     10,    9)
            # VeRi-Wild特征数量： (174,    1,  24,   153,   12,    14)
            # VehicleId特征数量： (113346, 1,  1,    229,    8,     1)
            self.global_branch = GlobalBranch(self.in_planes1, self.in_planes2)
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.baseline_neck_global = BaselineNeck(self.in_planes2, self.in_planes4)
            # self.classifier_model = nn.Linear(self.in_planes4, self.num_models,
            #                                   bias=False)  # model (1 for veri,153 for wild, 229 for VehicleId)
            self.classifier_color = nn.Linear(self.in_planes4, self.num_colors,
                                              bias=False)  # color (10 for veri,12 for wild, 8 for VehicleId)
            self.classifier_type = nn.Linear(self.in_planes4, self.num_types,
                                             bias=False)  # type (9 for veri, 14 for wild, 1 for VehicleId)
            # 基于Kaiming的初始化，简称He初始化
            # self.classifier_model.apply(weights_init_classifier)
            self.classifier_color.apply(weights_init_classifier)
            self.classifier_type.apply(weights_init_classifier)

        if self.use_global_transformer:
            if self.veri_wild or self.vehicle_id:
                self.model_transformer = GlobalAppearanceTransformer(inputChannel1=self.in_planes1,
                                                                     outputChannel=self.in_planes5)
            self.color_transformer = GlobalAppearanceTransformer(inputChannel1=self.in_planes1,
                                                                 outputChannel=self.in_planes5)
            if self.veri_776 or self.veri_wild:
                self.type_transformer = GlobalAppearanceTransformer(inputChannel1=self.in_planes1,
                                                                    outputChannel=self.in_planes5)
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.baseline_neck_global = BaselineNeck(self.in_planes5, self.in_planes4)
            # 基于Kaiming的初始化，简称He初始化
            if self.veri_wild or self.vehicle_id:
                self.classifier_model = nn.Linear(self.in_planes4, self.num_models,
                                                  bias=False)  # model (1 for veri,153 for wild, 229 for VehicleId)
                self.classifier_model.apply(weights_init_classifier)
            self.classifier_color = nn.Linear(self.in_planes4, self.num_colors,
                                              bias=False)  # color (10 for veri,12 for wild, 8 for VehicleId)
            self.classifier_color.apply(weights_init_classifier)
            if self.veri_776 or self.veri_wild:
                self.classifier_type = nn.Linear(self.in_planes4, self.num_types,
                                                 bias=False)  # type (9 for veri, 14 for wild, 1 for VehicleId)
                self.classifier_type.apply(weights_init_classifier)

        # local_parameters
        if self.use_spam:
            self.mask_aap = nn.AdaptiveAvgPool2d(16)
            self.attention = SPAM()  # with L-PAM
            # self.attention = SPAM3()  # L-PAM w/o MAM
            # self.attention = SPAM2()  # L-PAM w/o PIM
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.baseline_neck_local = BaselineNeck(self.in_planes4, self.in_planes4)
            # self.classifier_local_feat = nn.Linear(self.in_planes4, self.num_classes, bias=False)
            # self.classifier_local_feat.apply(weights_init_classifier)
            self.classifier_light_feat = nn.Linear(self.in_planes4, self.num_classes, bias=False)
            self.classifier_light_feat.apply(weights_init_classifier)
            self.classifier_brand_feat = nn.Linear(self.in_planes4, self.num_classes, bias=False)
            self.classifier_brand_feat.apply(weights_init_classifier)
            self.classifier_window_feat = nn.Linear(self.in_planes4, self.num_classes, bias=False)
            self.classifier_window_feat.apply(weights_init_classifier)

        # discriminative_parameters
        if self.use_safm:
            self.safm = SAFM(self.in_planes1)
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.bn = nn.BatchNorm2d(self.in_planes2)
            self.baseline_neck_discrim = BaselineNeck(self.in_planes2, self.in_planes4)
            self.classifier_dis_feat1 = nn.Linear(self.in_planes4, self.num_classes, bias=False)
            self.classifier_dis_feat1.apply(weights_init_classifier)
            self.classifier_dis_feat2 = nn.Linear(self.in_planes4, self.num_classes, bias=False)
            self.classifier_dis_feat2.apply(weights_init_classifier)
            self.classifier_dis_feat3 = nn.Linear(self.in_planes4, self.num_classes, bias=False)
            self.classifier_dis_feat3.apply(weights_init_classifier)

        self.loss_kwargs = loss_kwargs
        self.cross_entropy_loss = CrossEntropyLoss(self._cfg)
        self.triplet_loss = TripletLoss(self._cfg)

        # triplet loss
        if self.rank_list_loss and not self.tri_loss:
            # global feat loss function
            # local feat loss function
            # self.global_loss = Global_Loss()
            self.constraint_loss = PairWiseConstraintLoss()
        # focal loss with label smooth
        if self.use_focal_loss and not self.use_cross_entropy_loss:
            if self.veri_wild or self.vehicle_id:
                self.focal_loss_model = MultiClassFocalLoss()
            self.focal_loss_color = MultiClassFocalLoss()
            if self.veri_776 or self.veri_wild:
                self.focal_loss_type = MultiClassFocalLoss()
            self.focal_loss = FocalLossWithLabelSmooth2(self.num_classes)

        self.register_buffer('pixel_mean', torch.Tensor(pixel_mean).view(1, -1, 1, 1), True)
        self.register_buffer('pixel_std', torch.Tensor(pixel_std).view(1, -1, 1, 1), True)
        # self.halfGAP = nn.AdaptiveAvgPool2d((1, 256))

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        head = build_heads(cfg)
        return {
            'backbone': backbone,
            'head': head,
            'cfg': cfg,
            'num_classes': cfg.MODEL.HEADS.NUM_CLASSES,
            'num_models': cfg.MODEL.HEADS.NUM_MODELS,
            'num_colors': cfg.MODEL.HEADS.NUM_COLORS,
            'num_types': cfg.MODEL.HEADS.NUM_TYPES,
            'use_global': cfg.MODEL.BASELINE.USE_GLOBAL,
            'use_global_transformer': cfg.MODEL.BASELINE.USE_GLOBAL_TRANSFORMER,
            'use_spam': cfg.MODEL.BASELINE.USE_SPAM,
            'use_safm': cfg.MODEL.BASELINE.USE_SAFM,
            'tri_loss': cfg.MODEL.BASELINE.TRI_LOSS,
            'rank_list_loss': cfg.MODEL.BASELINE.RANK_LIST_LOSS,
            'use_cross_entropy_loss': cfg.MODEL.BASELINE.USE_CROSS_ENTROPY_LOSS,
            'use_focal_loss': cfg.MODEL.BASELINE.USE_FOCAL_LOSS,
            'alpha': cfg.MODEL.BASELINE.ALPHA,
            'beta': cfg.MODEL.BASELINE.BETA,
            'gamma': cfg.MODEL.BASELINE.GAMMA,
            'rho': cfg.MODEL.BASELINE.RHO,
            'pixel_mean': cfg.MODEL.PIXEL_MEAN,
            'pixel_std': cfg.MODEL.PIXEL_STD,
            'loss_kwargs':
                {
                    # loss name
                    'loss_names': cfg.MODEL.LOSSES.NAME,  # 交叉熵损失

                    # loss hyperparameters
                    'ce': {
                        'eps': cfg.MODEL.LOSSES.CE.EPSILON,
                        'alpha': cfg.MODEL.LOSSES.CE.ALPHA,
                        'scale': cfg.MODEL.LOSSES.CE.SCALE
                    },
                    'tri': {
                        'margin': cfg.MODEL.LOSSES.TRI.MARGIN,
                        'norm_feat': cfg.MODEL.LOSSES.TRI.NORM_FEAT,
                        'hard_mining': cfg.MODEL.LOSSES.TRI.HARD_MINING,
                        'scale': cfg.MODEL.LOSSES.TRI.SCALE
                    },
                    'circle': {
                        'margin': cfg.MODEL.LOSSES.CIRCLE.MARGIN,
                        'gamma': cfg.MODEL.LOSSES.CIRCLE.GAMMA,
                        'scale': cfg.MODEL.LOSSES.CIRCLE.SCALE
                    },
                    'cosface': {
                        'margin': cfg.MODEL.LOSSES.COSFACE.MARGIN,
                        'gamma': cfg.MODEL.LOSSES.COSFACE.GAMMA,
                        'scale': cfg.MODEL.LOSSES.COSFACE.SCALE
                    }
                }
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs):
        images = self.preprocess_image(batched_inputs)
        # 骨干网络输出
        feature = self.backbone(images)  # 骨干网络特征T
        if self.training:
            assert "targets" in batched_inputs, "Person ID annotation are missing in training!"
            # 标签
            targets = batched_inputs["targets"]
            # PreciseBN flag, When do preciseBN on different dataset, the number of classes in new dataset
            # may be larger than that in the original dataset, so the circle/arcface will
            # throw an error. We just set all the targets to 0 to avoid this problem.
            if targets.sum() < 0:
                targets.zero_()

            loss_global = 0.0
            loss_local = 0.0
            loss_discrim = 0.0
            global_feat = feature
            local_feat = feature
            discrim_feat = feature
            modelid = batched_inputs["modelids"]
            colorid = batched_inputs["colorids"]
            typeid = batched_inputs["typeids"]

            global_cls_loss = 0.0
            global_margin_loss = 0.0
            if self.use_global or self.use_global_transformer:
                if self.use_global:
                    color_feat, type_feat = self.global_branch(global_feat)  # (B, 2048, 1, 1)
                if self.use_global_transformer:
                    if self.veri_wild or self.vehicle_id:
                        model_feat = self.model_transformer(global_feat)  # (B, 256, 16, 16)
                    color_feat = self.color_transformer(global_feat)  # (B, 256, 16, 16)
                    if self.veri_776 or self.veri_wild:
                        type_feat = self.type_transformer(global_feat)  # (B, 256, 16, 16)
                if self.veri_wild or self.vehicle_id:
                    model_feat = self.gap(model_feat)  # (B, 256, 1, 1)
                color_feat = self.gap(color_feat)  # (B, 256, 1, 1)
                if self.veri_776 or self.veri_wild:
                    type_feat = self.gap(type_feat)  # (B, 256, 1, 1)
                # margin loss
                model_margin_loss = 0.0
                color_margin_loss = 0.0
                type_margin_loss = 0.0
                if self.tri_loss:
                    if self.veri_wild or self.vehicle_id:
                        model_margin_loss = self.triplet_loss(self.reshapeTensor(model_feat), targets)
                    color_margin_loss = self.triplet_loss(self.reshapeTensor(color_feat), targets)
                    if self.veri_776 or self.veri_wild:
                        type_margin_loss = self.triplet_loss(self.reshapeTensor(type_feat), targets)
                    global_margin_loss = self.alpha * (
                                model_margin_loss + color_margin_loss + type_margin_loss) / self.divide_num
                if self.rank_list_loss:
                    if self.veri_wild or self.vehicle_id:
                        model_margin_loss = self.constraint_loss(self.reshapeTensor(model_feat), targets)
                    color_margin_loss = self.constraint_loss(self.reshapeTensor(color_feat), targets)
                    if self.veri_776 or self.veri_wild:
                        type_margin_loss = self.constraint_loss(self.reshapeTensor(type_feat), targets)
                    global_margin_loss = self.alpha * (
                                model_margin_loss + color_margin_loss + type_margin_loss) / self.divide_num
                # classification loss is used to identity classify
                global_cls_loss = 0.0
                if self.veri_wild or self.vehicle_id:
                    model_feat = self.baseline_neck_global(model_feat)  # (B, 512)
                    model_score = self.classifier_model(model_feat)
                color_feat = self.baseline_neck_global(color_feat)  # (B, 512)
                color_score = self.classifier_color(color_feat)
                if self.veri_776 or self.veri_wild:
                    type_feat = self.baseline_neck_global(type_feat)  # (B, 512)
                    type_score = self.classifier_type(type_feat)
                model_cls_loss = color_cls_loss = type_cls_loss = 0.0
                if self.use_cross_entropy_loss:
                    if self.veri_wild or self.vehicle_id:
                        model_cls_loss = torch.nn.functional.cross_entropy(model_score, modelid)
                    color_cls_loss = torch.nn.functional.cross_entropy(color_score, colorid)
                    if self.veri_776 or self.veri_wild:
                        type_cls_loss = torch.nn.functional.cross_entropy(type_score, typeid)
                    global_cls_loss = self.alpha * (model_cls_loss + color_cls_loss + type_cls_loss) / self.divide_num
                if self.use_focal_loss:
                    if self.veri_wild or self.vehicle_id:
                        model_cls_loss = self.focal_loss_model(model_score, modelid)
                    color_cls_loss = self.focal_loss_color(color_score, colorid)
                    if self.veri_776 or self.veri_wild:
                        type_cls_loss = self.focal_loss_type(type_score, typeid)
                    global_cls_loss = self.alpha * (model_cls_loss + color_cls_loss + type_cls_loss) / self.divide_num
                loss_global = global_cls_loss + global_margin_loss

            local_margin_loss = 0.0
            local_cls_loss = 0.0
            if self.use_spam:
                # 局部特征处理
                # 求解局部特征：F*mask{i}
                mask = batched_inputs["mask"]
                mask = mask[:, 1:, :, :]  # 去除background， mask(B, N-1, H, W)
                mask = self.mask_aap(mask)  # (B, mask_num, 16, 16)
                _, C, H, W = local_feat.shape
                mask_feat = self.extract_mask_feature(local_feat, mask, mask.shape[1])  # (B, mask_num, C, H, W)
                # 平均掩码池化MGAP
                mask_feat = mask_feat.sum((-2, -1)) / (
                        mask.unsqueeze(2).repeat(1, 1, C, 1, 1).sum((-2, -1)).type(
                            torch.float32) + 1e-5)  # (B, mask_num, C)

                # 注意力机制SPAM模块
                # mask_feat = self.attention(mask_feat, local_feat, mask)  # (B, C, H, W)  (B, 2048, 16, 16)
                light_feat, brand_feat, window_feat = self.attention(mask_feat, local_feat, mask)  # (B, 512, 1, 1)
                # 池化
                # mask_feat = self.gap(mask_feat)  # (B, 2048, 1, 1)
                # 局部特征的边缘损失
                if self.tri_loss:
                    light_feat_margin_loss = self.triplet_loss(self.reshapeTensor(light_feat), targets)
                    brand_feat_margin_loss = self.triplet_loss(self.reshapeTensor(brand_feat), targets)
                    window_feat_margin_loss = self.triplet_loss(self.reshapeTensor(window_feat), targets)
                    local_margin_loss = self.beta * (
                            light_feat_margin_loss + brand_feat_margin_loss + window_feat_margin_loss) / 3
                if self.rank_list_loss:
                    light_feat_margin_loss = self.constraint_loss(self.reshapeTensor(light_feat), targets)
                    brand_feat_margin_loss = self.constraint_loss(self.reshapeTensor(brand_feat), targets)
                    window_feat_margin_loss = self.constraint_loss(self.reshapeTensor(window_feat), targets)
                    local_margin_loss = self.beta * (
                            light_feat_margin_loss + brand_feat_margin_loss + window_feat_margin_loss) / 3
                # 局部特征的分类损失

                # mask_feat = self.baseline_neck_local(mask_feat)         # (B, 512)
                # local_cls_score = self.classifier_local_feat(mask_feat)
                light_feat = self.baseline_neck_local(light_feat)
                brand_feat = self.baseline_neck_local(brand_feat)
                window_feat = self.baseline_neck_local(window_feat)

                light_cls_score = self.classifier_light_feat(light_feat)
                brand_cls_score = self.classifier_brand_feat(brand_feat)
                window_cls_score = self.classifier_window_feat(window_feat)
                if self.use_cross_entropy_loss:
                    light_cls_loss = torch.nn.functional.cross_entropy(light_cls_score, targets)
                    brand_cls_loss = torch.nn.functional.cross_entropy(brand_cls_score, targets)
                    window_cls_loss = torch.nn.functional.cross_entropy(window_cls_score, targets)
                    local_cls_loss = self.beta * (light_cls_loss + brand_cls_loss + window_cls_loss) / 3
                if self.use_focal_loss:
                    light_cls_loss = self.focal_loss(light_cls_score, targets)
                    brand_cls_loss = self.focal_loss(brand_cls_score, targets)
                    window_cls_loss = self.focal_loss(window_cls_score, targets)
                    local_cls_loss = self.beta * (light_cls_loss + brand_cls_loss + window_cls_loss) / 3
                loss_local = local_cls_loss + local_margin_loss

            discrim_cls_loss = 0.0
            discrim_margin_loss = 0.0
            if self.use_safm:
                # 细粒度特征提取SAFM
                dis_feat1, dis_feat2, dis_feat3 = self.safm(discrim_feat)  # (B, 2048, 1, 1)
                # metric learning: margin loss

                if self.tri_loss:
                    dis_feat1_margin_loss = self.triplet_loss(self.reshapeTensor(dis_feat1), targets)
                    dis_feat2_margin_loss = self.triplet_loss(self.reshapeTensor(dis_feat2), targets)
                    dis_feat3_margin_loss = self.triplet_loss(self.reshapeTensor(dis_feat3), targets)
                    discrim_margin_loss = self.gamma * (
                            dis_feat1_margin_loss + dis_feat2_margin_loss + dis_feat3_margin_loss) / 3
                if self.rank_list_loss:
                    discrim_margin_loss = self.gamma * (self.constraint_loss(self.reshapeTensor(dis_feat1), targets) +
                                                        self.constraint_loss(self.reshapeTensor(dis_feat2), targets) +
                                                        self.constraint_loss(self.reshapeTensor(dis_feat3),
                                                                             targets)) / 3
                # classification loss
                dis_feat1 = self.baseline_neck_discrim(dis_feat1)  # (B, 512)
                dis_feat2 = self.baseline_neck_discrim(dis_feat2)  # (B, 512)
                dis_feat3 = self.baseline_neck_discrim(dis_feat3)  # (B, 512)

                dis_feat1_cls_score = self.classifier_dis_feat1(dis_feat1)
                dis_feat2_cls_score = self.classifier_dis_feat2(dis_feat2)
                dis_feat3_cls_score = self.classifier_dis_feat3(dis_feat3)
                if self.use_cross_entropy_loss:
                    discrim_cls_loss = self.gamma * (torch.nn.functional.cross_entropy(dis_feat1_cls_score, targets)
                                                     + torch.nn.functional.cross_entropy(dis_feat2_cls_score, targets)
                                                     + torch.nn.functional.cross_entropy(dis_feat3_cls_score, targets)) / 3
                if self.use_focal_loss:
                    discrim_cls_loss = self.gamma * (self.focal_loss(dis_feat1_cls_score, targets)
                                                     + self.focal_loss(dis_feat2_cls_score, targets)
                                                     + self.focal_loss(dis_feat3_cls_score, targets)) / 3

                loss_discrim = discrim_cls_loss + discrim_margin_loss
            outputs = self.heads(feature, targets)

            loss_dict = self.losses(outputs, targets)
            loss_list = [global_cls_loss, global_margin_loss, local_cls_loss, local_margin_loss, discrim_cls_loss,
                         discrim_margin_loss]

            return loss_dict, loss_list
        else:
            outputs = self.heads(feature)
            return outputs

    def preprocess_image(self, batched_inputs):
        """
        Normalize and batch the input images.
        """
        if isinstance(batched_inputs, dict):
            images = batched_inputs['images']
        elif isinstance(batched_inputs, torch.Tensor):
            images = batched_inputs
        else:
            raise TypeError("batched_inputs must be dict or torch.Tensor, but get {}".format(type(batched_inputs)))
        # 图像处理：对于图片的每一个通道像素值，减去均值，并除以标准差。即将图片归一化为均值为0，标准差是1
        images.sub_(self.pixel_mean).div_(self.pixel_std)
        return images

    def extract_mask_feature(self, global_feat, mask, mask_num=3):
        # global_feat: (batch_size, C, W, H)
        # mask: (batch_size, mask_num, W, H)
        mask_feat = global_feat.new_zeros(size=global_feat.size(),
                                          requires_grad=global_feat.requires_grad)  # (batch_size, C, H, W)
        mask_feat = mask_feat.unsqueeze(1)  # (batch_size, 1, C, H, W)
        mask_feat = mask_feat.repeat(1, mask_num, 1, 1, 1)  # (batch_size, mask_num, C, H, W)
        for num in range(mask_num):
            mask_ex = mask[:, num, :, :].unsqueeze(1)  # (batch_size, H, W) -> (batch_size, 1, H, W)
            # (batch_size, i, C, H, W) = (batch_size, C, H, W) * (batch_size, 1, H, W)
            mask_feat[:, num, :, :, :] = global_feat * mask_ex
        return mask_feat  # (batch_size, mask_num, C, H, W)

    def reshapeTensor(self, feat):
        return feat.view(feat.shape[0], -1)

    # 损失计算
    def losses(self, outputs, gt_labels):
        """
        Compute loss from modeling's outputs, the loss function input arguments
        must be the same as the outputs of the model forwarding.
        """
        # model predictions
        # fmt: off
        pred_class_logits = outputs['pred_class_logits'].detach()
        cls_outputs = outputs['cls_outputs']
        pred_features = outputs['features']
        # fmt: on

        # Log prediction accuracy
        self.cross_entropy_loss.log_accuracy(pred_class_logits, gt_labels)

        loss_dict = {}
        loss_names = self.loss_kwargs['loss_names']

        if 'CrossEntropyLoss' in loss_names:
            ce_kwargs = self.loss_kwargs.get('ce')
            loss_dict['loss_cls'] = self.cross_entropy_loss(cls_outputs, gt_labels)

        if 'TripletLoss' in loss_names:
            tri_kwargs = self.loss_kwargs.get('tri')
            loss_dict['loss_triplet'] = self.triplet_loss(pred_features, gt_labels)

        if 'CircleLoss' in loss_names:
            circle_kwargs = self.loss_kwargs.get('circle')
            loss_dict['loss_circle'] = pairwise_circleloss(
                pred_features,
                gt_labels,
                circle_kwargs.get('margin'),
                circle_kwargs.get('gamma')
            ) * circle_kwargs.get('scale')

        if 'Cosface' in loss_names:
            cosface_kwargs = self.loss_kwargs.get('cosface')
            loss_dict['loss_cosface'] = pairwise_cosface(
                pred_features,
                gt_labels,
                cosface_kwargs.get('margin'),
                cosface_kwargs.get('gamma'),
            ) * cosface_kwargs.get('scale')

        return loss_dict
