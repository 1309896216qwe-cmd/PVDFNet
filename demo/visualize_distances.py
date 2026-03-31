import argparse
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import cv2
import torch
from PIL import Image
from matplotlib.lines import Line2D
from torch.backends import cudnn
import fastreid.data.transforms
from fastreid.config import get_cfg, configurable
from fastreid.data import CommDataset, samplers
from fastreid.data.build import fast_batch_collator
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.transforms import build_transforms, build_transforms_mask
from fastreid.engine import default_argument_parser, default_setup, DefaultTrainer
from fastreid.evaluation import inference_context
from fastreid.utils import comm
from fastreid.utils.checkpoint import Checkpointer
from fastreid.utils.logger import setup_logger
from sklearn.manifold import TSNE
from fastreid.data.data_utils import read_image, read_mask, DataLoaderX

cudnn.benchmark = True
setup_logger(name="fastreid")

logger = logging.getLogger('fastreid.visualize_result')
_root = os.getenv("FASTREID_DATASETS", "datasets")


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


def compute_euclidean_distance(feature, others):
    m, n = feature.size(0), others.size(0)
    dist_m = (
            torch.pow(feature, 2).sum(dim=1, keepdim=True).expand(m, n)
            + torch.pow(others, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    )
    dist_m.addmm_(feature, others.t(), beta=1, alpha=-2)
    return dist_m.cpu().numpy()


def get_color(labels):
    label_set = set()
    for i in range(len(labels)):
        label_set.add(labels[i])

    # 生成颜色列表
    colors = [
        "#FF0000",  # 红色
        "#00FF00",  # 绿色
        "#0000FF",  # 蓝色
        "#FFFF00",  # 黄色
        "#FF00FF",  # 紫色
        "#00FFFF",  # 青色
        "#FFA500",  # 橙色
        "#800080",  # 深紫色
    ]
    markers = ['o', 's', '^', 'd', '*', '+', 'p', 'h']

    # 将id与index对应
    index = {}
    j = 0
    for i in label_set:
        index[i] = j
        j += 1

    color = []
    marker = []
    for i in range(len(labels)):
        ind = index[labels[i]]
        color.append(colors[ind])
        marker.append(markers[ind])
    legend_color = []
    legend_label = []
    legend_marker = []
    for i in label_set:
        legend_label.append(i)
        legend_color.append(colors[index[i]])
        legend_marker.append(markers[index[i]])
    return color, marker, legend_label, legend_color, legend_marker


def plot_image(X_embedded, Y):
    figure = plt.figure(figsize=(6, 5), dpi=80)
    color, marker, legend_label, legend_color, legend_marker = get_color(Y)  # 为6个点配置颜色
    x = X_embedded[:, 0]  # 横坐标
    y = X_embedded[:, 1]  # 纵坐标
    plt.subplots_adjust(left=0.1, right=0.85, bottom=0.1, top=0.9)
    for i in range(len(x)):
        plt.scatter(x=x[i], y=y[i], marker=marker[i], s=100, color=color[i])
    legend_elements = [Line2D([], [], marker=marker, color=color, label=label,
                              markerfacecolor=color, markeredgecolor=color,
                              linestyle='none', markersize=8)
                       for color, label, marker in zip(legend_color, legend_label, legend_marker)]
    plt.legend(handles=legend_elements, loc='center right', labelspacing=1.5, borderaxespad=1.5, frameon=False,
               bbox_to_anchor=(1.2, 0.5), ncol=1, prop=None, fontsize='small', handletextpad=0.5)
    plt.show()


def build_test_loader(cfg, dataset_name):
    return build_reid_test_loader(cfg, dataset_name=dataset_name)


def _test_loader_from_config(cfg, *, dataset_name=None, test_set=None, num_query=0, transform=None,
                             transforms_mask=None, **kwargs):
    # 定义数据转换模块
    if transform is None:
        transform = build_transforms(cfg, is_train=False)
    if transforms_mask is None:
        transforms_mask = build_transforms_mask(cfg, is_train=False)
    if test_set is None:
        assert dataset_name is not None, "dataset_name must be explicitly passed in when test_set is not provided"
        # 处理数据集
        data = DATASET_REGISTRY.get(dataset_name)(root=_root, **kwargs)
        if comm.is_main_process():
            data.show_test()
        test_items = data.gallery
        # 处理后的测试集
        mask_num = cfg.DATALOADER.MASK_NUM
        test_set = CommDataset(test_items, transform, transforms_mask, mask_num, relabel=False)
        num_instance = cfg.DATALOADER.NUM_INSTANCE
        mini_batch_size = cfg.SOLVER.IMS_PER_BATCH // comm.get_world_size()
        sampler = samplers.BalancedIdentitySampler(test_set.img_items, mini_batch_size, num_instance)
        # Update query number
    return {
        "test_set": test_set,
        "sampler": sampler,
        "test_batch_size": cfg.TEST.IMS_PER_BATCH,
        "num_workers": cfg.DATALOADER.NUM_WORKERS
    }


# 构建测试数据集
@configurable(from_config=_test_loader_from_config)  # 指定配置对象，从中读取配置属性。即从_test_loader_from_config读取参数
def build_reid_test_loader(test_set, *, sampler=None, test_batch_size, num_workers=0):
    mini_batch_size = test_batch_size // comm.get_world_size()
    batch_sampler = torch.utils.data.sampler.BatchSampler(sampler, mini_batch_size, True)
    test_loader = DataLoaderX(
        comm.get_local_rank(),
        dataset=test_set,
        batch_sampler=batch_sampler,
        num_workers=num_workers,  # save some memory
        collate_fn=fast_batch_collator,
        pin_memory=True,
    )
    return test_loader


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
    data_loader = build_test_loader(cfg, cfg.DATASETS.TESTS[0])  # 构建数据集
    model = DefaultTrainer.build_model(cfg)  # 构建模型，不会加载cfg权重
    # 加载模型参数
    Checkpointer(model).load(cfg.MODEL.WEIGHTS)  # load trained model
    _data_loader_iter = iter(data_loader)
    transform_test = fastreid.data.transforms.build_transforms(cfg, is_train=False)
    transform_mask = fastreid.data.transforms.build_transforms_mask(cfg, is_train=False)
    model.eval()
    with inference_context(model), torch.no_grad():
        for i in range(2):
            data = next(_data_loader_iter)
            if i == 0:
                continue
            Y = data["targets"]
            Y = Y.cpu()
            Y = Y.numpy()
            Y = Y.tolist()
            outputs = model(data)
            outputs = outputs.cpu()
            outputs = outputs.numpy()
            tsne = TSNE(n_components=2, init='pca', random_state=42, perplexity=25, early_exaggeration=10,
                        learning_rate=1000, n_iter=2000)
            X = tsne.fit_transform(outputs)
            x_min, x_max = X.min(0), X.max(0)
            X_norm = ((X - x_min) / (x_max - x_min) * 2 - 1) * 50
            plot_image(X_norm, Y)
