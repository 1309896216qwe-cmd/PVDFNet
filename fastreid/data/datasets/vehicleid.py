# -*- coding: UTF-8 -*-
"""
@File    ：vehicleid.py.py
@Author  ：Euphoria-zy
@Description：deal vehicleid dataset
@Date    ：2024/3/30 16:04
"""

import os.path as osp
import random

from .bases import ImageDataset
from ..datasets import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class VehicleID(ImageDataset):
    """VehicleID.

    Train dataset statistics:
        - identities: 13164.
        - images: 113346.
    """
    dataset_dir = "/home/wangshuilong/zhouyun/ASSEN/datasets/vehicleid"
    mask_dir = "/home/wangshuilong/zhouyun/ASSEN/datasets/mask/VehicleId/image"
    dataset_name = "vehicleid"

    def __init__(self, root='datasets', test_list='', **kwargs):
        # self.dataset_dir = osp.join(root, self.dataset_dir)

        self.image_dir = osp.join(self.dataset_dir, 'image')
        self.train_list = osp.join(self.dataset_dir, 'train_test_split/train_list.txt')
        # imgId2vId
        self.img_vId_list = osp.join(self.dataset_dir, 'attribute/img2vid.txt')
        # vId2Color
        self.vId_color_list = osp.join(self.dataset_dir, 'attribute/color_attr.txt')
        # vId2Model
        self.vId_model_list = osp.join(self.dataset_dir, 'attribute/model_attr.txt')
        self.numOfImg = set()
        self.numOfModel = set()
        self.numOfColor = set()
        if test_list:
            self.test_list = test_list
        else:
            self.test_list = osp.join(self.dataset_dir, 'train_test_split/test_list_13164.txt')

        required_files = [
            self.dataset_dir,
            self.image_dir,
            self.train_list,
            self.test_list,
            self.img_vId_list,
            self.vId_color_list,
            self.vId_model_list
        ]
        self.check_before_run(required_files)
        # 处理属性文件
        self.img2vId = self.processImg2vId(self.img_vId_list)
        self.vId2Color = self.processVid2Color(self.vId_color_list)
        self.vId2Model = self.processVid2Model(self.vId_model_list)
        # 处理训练列表：img -> vehicleId，train阶段vId: vehicleid_vid
        train = self.process_dir(self.train_list, is_train=True)
        # 处理测试集列表
        query, gallery = self.process_dir(self.test_list, is_train=False)

        super(VehicleID, self).__init__(train, query, gallery, **kwargs)

    def process_dir(self, list_file, is_train=True):
        img_list_lines = open(list_file, 'r').readlines()
        dataset = []
        for idx, line in enumerate(img_list_lines):
            line = line.strip()
            img_id = line.split(' ')[0]  # imgId
            vid = int(line.split(' ')[1])  # vehicleId
            img_path = osp.join(self.image_dir, img_id + '.jpg')
            cam_id = int(img_id)
            view_id = -1
            model_id = -1
            color_id = -1
            if is_train:
                if vid in self.vId2Model:
                    model_id = self.vId2Model[vid]
                if vid in self.vId2Color:
                    color_id = self.vId2Color[vid]
                vid = self.dataset_name + "_" + str(vid)
                cam_id = self.dataset_name + "_" + str(img_id)
            type_id = -1
            mask_path = osp.join(self.mask_dir, img_id+".png")
            # 返回元组(img_path, vId, camId, viewId, timeId, modelId, colorId, typeId)
            dataset.append((img_path, vid, cam_id, view_id, model_id, color_id, type_id, mask_path))

        if is_train:
            return dataset
        else:
            random.shuffle(dataset)
            vid_container = set()
            query = []
            gallery = []
            for sample in dataset:
                if sample[1] not in vid_container:
                    vid_container.add(sample[1])
                    gallery.append(sample)
                else:
                    query.append(sample)

            return query, gallery
            # random.shuffle(dataset)  # 打乱数据集
            # vid_container = set()  # 车辆id去重
            # imgId_container = set()  # 图片去重
            # query = []
            # gallery = []
            # for sample in dataset:
            #     if sample[1] not in vid_container and sample[2] not in imgId_container:
            #         vid_container.add(sample[1])
            #         imgId_container.add(sample[2])
            #         query.append(sample)  # 查询集包含所有vid且不重复
            # for sample in dataset:
            #     if sample[2] not in imgId_container:
            #         gallery.append(sample)
            # return query, gallery

    # 处理imgid与车辆id的对应关系
    def processImg2vId(self, img2vId):
        img_vId_lines = open(img2vId, 'r').readlines()
        img2vId = {}
        for idx, line in enumerate(img_vId_lines):
            line = line.strip()
            imgid = line.split(' ')[0]  # imgId
            vid = int(line.split(' ')[1])  # vehicleId
            img2vId[imgid] = vid
        return img2vId

    # 处理车辆id与颜色的关系
    def processVid2Color(self, vId2Color):
        vId_color_lines = open(vId2Color, 'r').readlines()
        vId2Color = {}
        for idx, line in enumerate(vId_color_lines):
            line = line.strip()
            vId = int(line.split(' ')[0])  # vehicleId
            colorId = int(line.split(' ')[1])  # colorId
            vId2Color[vId] = colorId
        return vId2Color

    # 处理车辆id与类型的关系
    def processVid2Model(self, vId2Model):
        vId_model_lines = open(vId2Model, 'r').readlines()
        vId2Model = {}
        for idx, line in enumerate(vId_model_lines):
            line = line.strip()
            vId = int(line.split(' ')[0])  # vehicleId
            modelId = int(line.split(' ')[1])  # modelId
            vId2Model[vId] = modelId
        return vId2Model


@DATASET_REGISTRY.register()
class SmallVehicleID(VehicleID):
    """VehicleID.
    Small test dataset statistics:
        - identities: 800.
        - images: 6493.
    """

    def __init__(self, root='datasets', **kwargs):
        dataset_dir = osp.join(root, self.dataset_dir)
        self.test_list = osp.join(dataset_dir, 'train_test_split/test_list_800.txt')

        super(SmallVehicleID, self).__init__(root, self.test_list, **kwargs)


@DATASET_REGISTRY.register()
class MediumVehicleID(VehicleID):
    """VehicleID.
    Medium test dataset statistics:
        - identities: 1600.
        - images: 13377.
    """

    def __init__(self, root='datasets', **kwargs):
        dataset_dir = osp.join(root, self.dataset_dir)
        self.test_list = osp.join(dataset_dir, 'train_test_split/test_list_1600.txt')

        super(MediumVehicleID, self).__init__(root, self.test_list, **kwargs)


@DATASET_REGISTRY.register()
class LargeVehicleID(VehicleID):
    """VehicleID.
    Large test dataset statistics:
        - identities: 2400.
        - images: 19777.
    """

    def __init__(self, root='datasets', **kwargs):
        dataset_dir = osp.join(root, self.dataset_dir)
        self.test_list = osp.join(dataset_dir, 'train_test_split/test_list_2400.txt')

        super(LargeVehicleID, self).__init__(root, self.test_list, **kwargs)
