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


def get_heatmap(weights, featuremap, image, imagePath, output_dir):
    """
    绘制heatmap
    :param np.ndarray weights: 不同层的权重 C
    :param np.ndarray featuremap: featuremap C,H,W
    :param np.ndarray image: 原图 H,W,3
    :param imagePath: 图片路径
    :param output_dir: 保存路径
    :return:
    """
    weights = weights.cpu()
    weights = weights.numpy()  # GAP后的权重
    featuremap = featuremap.cpu()
    featuremap = featuremap.numpy()  # 最后一层特征图。转numpy数组
    # featuremap = np.squeeze(featuremap, axis=0)
    heatmap = np.sum(featuremap * weights.reshape([-1, 1, 1]), axis=0)  # [B, H, W]

    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap)) * 255
    # heatmap = heatmap * 255
    # heatmap[heatmap > 200] = 25
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap = heatmap.astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    img1 = (heatmap * 0.4).astype(np.uint8)
    img2 = image.astype(np.uint8)
    img3 = (heatmap * 0.4 + image * 0.5).astype(np.uint8)
    imageName = imagePath.split('/')[-1]
    name = imageName.split('.')[0] + "_heatmap"
    extension = imageName.split('.')[1]
    cv2.imwrite('{}/{}.{}'.format(output_dir, name + "1", extension), img1)
    cv2.imwrite('{}/{}.{}'.format(output_dir, name + "2", extension), img2)
    cv2.imwrite('{}/{}.{}'.format(output_dir, name + "3", extension), img3)
    logger.info("save heatmap into {}/{}.{}".format(output_dir, name, extension))

def getPartHeatmap(x, model):
    features = model.backbone(x)
    weights = model.heads(features)
    mask = read_mask("./0052094.png", 4)
    mask = transform_mask(mask)
    mask = mask[1:, :, :]  # 去除background， mask(B, N-1, H, W)
    mask = model.mask_aap(mask)  # (B, mask_num, 16, 16)
    light_mask = mask[0, :, :]
    _, C, H, W = features.shape
    light_mask = light_mask.unsqueeze(0)
    features = features.squeeze(0)
    light_mask = light_mask.cuda()

    light_feat = features * light_mask
    return weights, light_feat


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
    # transform_test = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # ])

    file_paths = []
    for root, dirs, files in os.walk(img_dir):
        for file in files:
            file_path = os.path.join(root, file)
            file_paths.append(file_path)
    pixel_mean = [0.485 * 255, 0.456 * 255, 0.406 * 255]
    pixel_mean_tensor = torch.tensor(pixel_mean, dtype=torch.float32).view(1, -1, 1, 1)
    pixel_std = [0.229 * 255, 0.224 * 255, 0.225 * 255]
    pixel_std_tensor = torch.tensor(pixel_std, dtype=torch.float32).view(1, -1, 1, 1)
    with inference_context(model), torch.no_grad():
        for i, img_path in enumerate(file_paths):
            # model(x)
            print(img_path)
            img = read_image(img_path)
            x = transform_test(img)
            x = x.unsqueeze(0)
            x = x.sub_(pixel_mean_tensor).div_(pixel_std_tensor)
            x = x.to("cuda")

            model.eval()
            weights, feature = getPartHeatmap(x, model)
            # features = model.backbone(x)
            # color_feat = model.type_transformer(features)
            # # weights = model.heads(features)
            # weights = model.gap(color_feat)
            # weights = model.reshapeTensor(weights)
            img_numpy = np.array(img)
            get_heatmap(weights, feature, img_numpy, img_path, output_dir=cfg.OUTPUT_DIR)
