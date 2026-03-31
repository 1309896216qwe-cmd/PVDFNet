# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

from torch.utils.data import Dataset

from .data_utils import read_image, read_mask
import numpy as np
import torch.nn.functional as F


class CommDataset(Dataset):
    """Image Person ReID Dataset"""

    def __init__(self, img_items, transform=None, transform_mask=None, mask_num=3, relabel=True):
        self.img_items = img_items
        self.transform = transform
        self.transform_mask = transform_mask
        self.relabel = relabel
        self.mask_num = mask_num

        vid_set = set()
        cam_set = set()
        view_set = set()
        model_set = set()
        color_set = set()
        type_set = set()
        for i in img_items:
            vid_set.add(i[1])
            cam_set.add(i[2])
            view_set.add(i[3])
            model_set.add(i[4])
            color_set.add(i[5])
            type_set.add(i[6])

        self.vids = sorted(list(vid_set))
        self.cams = sorted(list(cam_set))
        self.views = sorted(list(view_set))
        self.models = sorted(list(model_set))
        self.colors = sorted(list(color_set))
        self.types = sorted(list(type_set))

        if relabel:
            self.vid_dict = dict([(p, i) for i, p in enumerate(self.vids)])
            self.cam_dict = dict([(p, i) for i, p in enumerate(self.cams)])
            self.view_dict = dict([(p, i) for i, p in enumerate(self.views)])
            self.model_dict = dict([(p, i) for i, p in enumerate(self.models)])
            self.color_dict = dict([(p, i) for i, p in enumerate(self.colors)])
            self.type_dict = dict([(p, i) for i, p in enumerate(self.types)])

    def __len__(self):
        return len(self.img_items)

    def __getitem__(self, index):
        img_item = self.img_items[index]
        img_path = img_item[0]
        vid = img_item[1]
        camid = img_item[2]
        viewid = img_item[3]
        modelid = img_item[4]
        colorid = img_item[5]
        typeid = img_item[6]
        mask_path = img_item[7]  # 掩码路径
        img = read_image(img_path)
        mask = read_mask(mask_path, self.mask_num)  # 将掩码图像转为张量
        if self.transform is not None:
            img = self.transform(img)
        if self.transform_mask is not None:
            try:
                mask = self.transform_mask(mask)
            except Exception as e:
                print(mask.shape)
                print(mask_path)
        if self.relabel:
            vid = self.vid_dict[vid]
            camid = self.cam_dict[camid]
            viewid = self.view_dict[viewid]
            modelid = self.model_dict[modelid]
            colorid = self.color_dict[colorid]
            typeid = self.type_dict[typeid]
        return {
            "images": img,
            "targets": vid,
            "camids": camid,
            "viewids": viewid,
            "modelids": modelid,
            "colorids": colorid,
            "typeids": typeid,
            "img_paths": img_path,
            "mask": mask
        }

    @property
    def num_classes(self):
        return len(self.vids)

    @property
    def num_colors(self):
        return len(self.colors)

    @property
    def num_types(self):
        return len(self.types)

    @property
    def num_models(self):
        return len(self.models)
