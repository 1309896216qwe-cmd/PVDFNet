# -*- coding: UTF-8 -*-
"""
@File    ：veri.py.py
@Author  ：Euphoria-zy
@Description：deal veri dataset
@Date    ：2024/3/30 15:13
"""

import glob
import os.path as osp
import re

from .bases import ImageDataset
from ..datasets import DATASET_REGISTRY
import json
import numpy as np
import pdb


# 将数据集类注册到数据集注册表中
@DATASET_REGISTRY.register()
class VeRi(ImageDataset):
    """VeRi.
    Dataset statistics:
        - identities: 775.
        - images: 37778 (train) + 1678 (query) + 11579 (gallery).
    """
    dataset_dir = "/home/wangshuilong/zhouyun/ASSEN/datasets/VeRi"
    mask_dir = "/home/wangshuilong/zhouyun/ASSEN/datasets/mask/VeRi"
    dataset_name = "veri"

    def __init__(self, root='datasets', **kwargs):
        self.dataset_dir = osp.join(root, self.dataset_dir)

        self.train_dir = osp.join(self.dataset_dir, 'image_train')
        self.train_mask_dir = osp.join(self.mask_dir, 'train')
        self.query_dir = osp.join(self.dataset_dir, 'image_query')
        self.query_mask_dir = osp.join(self.mask_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'image_test')
        self.gallery_mask_dir = osp.join(self.mask_dir, 'test')

        required_files = [
            self.dataset_dir,
            self.train_dir,
            self.query_dir,
            self.gallery_dir,
        ]
        # 检查文件路径是否存在
        self.check_before_run(required_files)

        train = self.process_dir(self.train_dir, self.train_mask_dir)
        query = self.process_dir(self.query_dir, self.query_mask_dir, is_train=False)
        gallery = self.process_dir(self.gallery_dir, self.gallery_mask_dir, is_train=False)

        super(VeRi, self).__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, mask_dir_path, is_train=True):
        # 查找与给定模式匹配的所有文件路径，并将这些路径存储在img_paths列表中。
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        # 匹配xxx_c123这种字符串
        pattern = re.compile(r'([\d]+)_c(\d\d\d)')

        if is_train:
            # 训练集视点关系txt
            train_view_dir = osp.join(dir_path[0:-11], 'color_type_label.txt')  # VeRi/train_view_label.txt
            fr = open(train_view_dir, 'r')
            vid_color = {}
            vid__type = {}
            for line in fr.readlines():
                line = line.strip()
                k = int(line.split(' ')[1])  # 车辆：vid
                color = int(line.split(' ')[3])  # 颜色
                type = int(line.split(' ')[4])   # type
                vid_color[k] = color
                vid__type[k] = type
            fr.close()

        dataset = []
        for img_path in img_paths:
            vid, cam_id = map(int, pattern.search(img_path).groups())
            if vid == -1:
                continue  # junk images are just ignored
            assert 0 <= vid <= 776  # vid == 0 means background
            assert 0 <= cam_id <= 20
            cam_id -= 1  # index starts from 0
            view_id = -1
            model_id = -1
            color_id = -1
            type_id = -1
            if is_train:
                # img_path: image_train/*.jpg
                color_id = vid_color[vid]   # colorId
                type_id = vid__type[vid]   # typeId
            image_name = img_path[-24:-4] + ".png"
            if is_train:
                vid = self.dataset_name + "_" + str(vid)
            mask_path = osp.join(mask_dir_path, image_name)
            dataset.append((img_path, vid, cam_id, view_id, model_id, color_id, type_id, mask_path))
        return dataset


"""
        data = []
        for img_path in img_paths:
            pid, camid = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            assert 0 <= pid <= 776
            assert 1 <= camid <= 20
            camid -= 1  # index starts from 0
            if is_train:
                pid = self.dataset_name + "_" + str(pid)
                camid = self.dataset_name + "_" + str(camid)
            data.append((img_path, pid, camid))

        return data
"""
