import argparse
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import cv2
import torch
from PIL import Image
from torch.backends import cudnn
import fastreid.data.transforms
from fastreid.config import get_cfg
from fastreid.engine import default_argument_parser, default_setup, DefaultTrainer
from fastreid.evaluation import inference_context
from fastreid.utils.checkpoint import Checkpointer
from fastreid.utils.logger import setup_logger
from fastreid.data.data_utils import read_image, read_mask

cudnn.benchmark = True
setup_logger(name="fastreid")

logger = logging.getLogger('fastreid.visualize_result')


def setup(args):
    """
    Create configs and perform basic setups.
    """
    # 从fastreid config/defaults.py读取模型训练和评估参数
    cfg = get_cfg()
    # 合并外部配置文件的参数
    print(args.config_file)
    cfg.merge_from_file(args.config_file)
    # 合并args.opts中的未被其他参数匹配的命令行参数（MODEL.DEVICE "cuda:0"）
    cfg.merge_from_list(args.opts)
    # 冻结配置对象，不能修改属性
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def get_parser():
    parser = argparse.ArgumentParser(description="Feature extraction with reid models")
    parser.add_argument("--config-file", metavar="FILE", help="path to config file", )
    parser.add_argument("--num-gpus", type=int, default=1, help="number of gpus *per machine*")
    parser.add_argument("--test-dir", metavar="FILE", default="", help="path of test images")
    # 未被其他参数匹配的命令行参数都收集到"opts"参数中
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


class GradCAM():
    '''
    Grad-cam: Visual explanations from deep networks via gradient-based localization
    Selvaraju R R, Cogswell M, Das A, et al.
    https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html
    '''

    def __init__(self, model, target_layers, use_cuda=True):
        super(GradCAM).__init__()
        self.use_cuda = use_cuda
        self.model = model
        self.target_layers = target_layers

        self.target_layers.register_forward_hook(self.forward_hook)
        self.target_layers.register_full_backward_hook(self.backward_hook)

        self.activations = []
        self.grads = []

    def forward_hook(self, module, input, output):
        self.activations.append(output[0])

    def backward_hook(self, module, grad_input, grad_output):
        self.grads.append(grad_output[0].detach())

    def calculate_cam(self, model_input):
        if self.use_cuda:
            device = torch.device('cuda')
            self.model.to(device)  # Module.to() is in-place method
            model_input = model_input.to(device)  # Tensor.to() is not a in-place method
        self.model.eval()

        # forward
        features = self.model.backbone(model_input)
        # 颜色热力图
        # features = self.model.color_transformer(features)
        # features = self.model.gap(features)
        # features = self.model.baseline_neck_global(features)
        # y_hat = self.model.classifier_color(features)

        # 车型热力图
        # features = self.model.type_transformer(features)
        # features = self.model.gap(features)
        # features = self.model.baseline_neck_global(features)
        # y_hat = self.model.classifier_type(features)

        # 生产商热力图
        # features = self.model.model_transformer(features)
        # features = self.model.gap(features)
        # features = self.model.baseline_neck_global(features)
        # y_hat = self.model.classifier_model(features)

        # 部件热力图
        # y_hat = self.getPartHeatmap(features, self.model)

        # discrim_feat1
        # feat1, _, _ = self.model.safm(features)
        # feat1 = self.model.baseline_neck_discrim(feat1)
        # y_hat = self.model.classifier_dis_feat1(feat1)

        # discrim_feat2
        _, feat2, _ = self.model.safm(features)
        feat2 = self.model.baseline_neck_discrim(feat2)
        y_hat = self.model.classifier_dis_feat2(feat2)

        # discrim_feat3
        # _, _, feat3 = self.model.safm(features)
        # feat3 = self.model.baseline_neck_discrim(feat3)
        # y_hat = self.model.classifier_dis_feat3(feat3)

        y_hat.requires_grad_(True)
        max_class = np.argmax(y_hat.cpu().data.numpy(), axis=1)

        # backward
        model.zero_grad()
        y_c = y_hat[0, max_class]
        y_c.backward()

        # get activations and gradients
        activations = self.activations[0].cpu().data.numpy().squeeze()
        grads = self.grads[0].cpu().data.numpy().squeeze()

        # calculate weights
        weights = np.sum(grads.reshape(grads.shape[0], -1), axis=1)
        # weights = (weights - np.min(weights)) / (np.max(weights) - np.min(weights))
        # weights = np.abs(weights)
        weights = weights.reshape(-1, 1, 1)
        cam = (weights * activations).mean(axis=0)
        cam = np.maximum(cam, 0)  # ReLU
        # cam = cam / cam.max()
        return cam

    def getPartHeatmap(self, features, model):
        mask = read_mask("./0067109.png", 4)
        mask = transform_mask(mask)
        mask = mask.unsqueeze(0)
        mask = mask[:, 1:, :, :]  # 去除background， mask(B, N-1, H, W)
        mask = model.mask_aap(mask)  # (B, mask_num, 16, 16)
        mask = mask.cuda()
        _, C, H, W = features.shape
        mask_feat = model.extract_mask_feature(features, mask, mask.shape[1])  # (B, mask_num, C, H, W)
        # 平均掩码池化MGAP
        mask_feat = mask_feat.sum((-2, -1)) / (
                mask.unsqueeze(2).repeat(1, 1, C, 1, 1).sum((-2, -1)).type(
                    torch.float32) + 1e-5)  # (B, mask_num, C)
        # light_feat, _, _ = model.attention(mask_feat, features, mask)
        # light_feat = model.baseline_neck_local(light_feat)
        # light_cls_score = model.classifier_light_feat(light_feat)
        _, brand_feat, _ = model.attention(mask_feat, features, mask)
        brand_feat = model.baseline_neck_local(brand_feat)
        brand_cls_score = model.classifier_brand_feat(brand_feat)
        # _, _, window_feat = model.attention(mask_feat, features, mask)
        # window_mask = mask[:, 2, :, :].unsqueeze(1)
        # window_feat = window_feat * window_mask
        # window_feat = model.baseline_neck_local(window_feat)
        # window_cls_score = model.classifier_window_feat(window_feat)
        return brand_cls_score

    @staticmethod
    def show_cam_on_image(image, cam):
        # image: [H,W,C]
        h, w = image.shape[:2]

        cam = cv2.resize(cam, (w, h))
        cam = cam / cam.max()
        heatmap = cv2.applyColorMap((255 * cam).astype(np.uint8), cv2.COLORMAP_JET)  # [H,W,C]
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        image = image / image.max()
        heatmap = heatmap / heatmap.max()

        result = 0.3 * heatmap + 0.6 * image
        result = (result - result.min()) / (result.max() - result.min())
        # img = (result * 255).astype(np.uint8)
        # cv2.imwrite('heatmap.jpg', img)
        # plt.figure()
        plt.imshow((result * 255).astype(np.uint8))
        # plt.colorbar(shrink=0.8)
        plt.tight_layout()
        plt.axis("off")
        plt.show()

    @staticmethod
    def preprocess_image(img, mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
                         std=[0.229 * 255, 0.224 * 255, 0.225 * 255]):
        preprocessing = Compose([
            ToTensor(),
            Normalize(mean=mean, std=std)
        ])
        return preprocessing(img.copy()).unsqueeze(0)


if __name__ == "__main__":
    """
    ---------- usage example ---------- 
    -- you can simply insert VisualizeHeatmapOfReID() in the train.py or main.py
    -- and then set value of imgs_dir
    """
    args = get_parser().parse_args()
    img_dir = args.test_dir
    cfg = setup(args)
    cfg.defrost()
    cfg.MODEL.BACKBONE.PRETRAIN = False
    model = DefaultTrainer.build_model(cfg)  # 构建模型，不会加载cfg权重
    # 加载模型参数
    Checkpointer(model).load(cfg.MODEL.WEIGHTS)  # load trained model

    transform_test = fastreid.data.transforms.build_transforms(cfg, is_train=False)
    transform_mask = fastreid.data.transforms.build_transforms_mask(cfg, is_train=False)

    file_paths = []
    for root, dirs, files in os.walk(img_dir):
        for file in files:
            file_path = os.path.join(root, file)
            file_paths.append(file_path)
    pixel_mean = [0.485 * 255, 0.456 * 255, 0.406 * 255]
    pixel_mean_tensor = torch.tensor(pixel_mean, dtype=torch.float32).view(1, -1, 1, 1)
    pixel_std = [0.229 * 255, 0.224 * 255, 0.225 * 255]
    pixel_std_tensor = torch.tensor(pixel_std, dtype=torch.float32).view(1, -1, 1, 1)
    target_layers = model.backbone.layer4[-1]
    # target_layers = model.color_transformer
    with inference_context(model):
        for i, img_path in enumerate(file_paths):
            # model(x)
            print(img_path)
            img = read_image(img_path)
            x = transform_test(img)
            img = np.array(img, dtype=np.uint8)
            x = x.unsqueeze(0)
            x = x.sub_(pixel_mean_tensor).div_(pixel_std_tensor)

            grad_cam = GradCAM(model, target_layers, True)
            cam = grad_cam.calculate_cam(x)
            GradCAM.show_cam_on_image(img, cam)
