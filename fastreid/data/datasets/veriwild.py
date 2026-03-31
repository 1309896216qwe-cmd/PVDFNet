# encoding: utf-8
"""
@author:  Jinkai Zheng
@contact: 1315673509@qq.com
"""
import os
import os.path as osp

from .bases import ImageDataset
from ..datasets import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class VeRiWild(ImageDataset):
    """VeRi-Wild.

    Reference:
        Lou et al. A Large-Scale Dataset for Vehicle Re-Identification in the Wild. CVPR 2019.

    URL: `<https://github.com/PKU-IMRE/VERI-Wild>`_

    Train dataset statistics:
        - identities: 30671.
        - images: 277797.
    """
    dataset_dir = "/home/wangshuilong/zhouyun/ASSEN/datasets/VeRi-Wild"
    mask_path = "/home/wangshuilong/zhouyun/ASSEN/datasets/mask/VeRi-Wild/images"
    dataset_name = "veriwild"

    def __init__(self, root='datasets', query_list='', gallery_list='', **kwargs):
        self.dataset_dir = osp.join(root, self.dataset_dir)

        self.image_dir = osp.join(self.dataset_dir, 'images')
        self.train_list = osp.join(self.dataset_dir, 'train_test_split/train_list.txt')
        self.vehicle_info = osp.join(self.dataset_dir, 'train_test_split/vehicle_info.txt')
        self.num_train_features = ()
        if query_list and gallery_list:
            self.query_list = query_list
            self.gallery_list = gallery_list
        else:
            self.query_list = osp.join(self.dataset_dir, 'train_test_split/test_3000_id_query.txt')
            self.gallery_list = osp.join(self.dataset_dir, 'train_test_split/test_3000_id.txt')

        required_files = [
            self.image_dir,
            self.train_list,
            self.query_list,
            self.gallery_list,
            self.vehicle_info,
        ]
        self.check_before_run(required_files)
        # 处理vehicle_info.txt，与图片关联的vId,camId，imgPath,viewId, timeId,
        (self.imgid2vid, self.imgid2camid, self.imgid2imgpath, self.imgid2viewId, self.imgid2timeId,
         self.imgid2modelId, self.imgid2colorId, self.imgid2typeId) = self.process_vehicle(self.vehicle_info)
        # 处理train_list.txt
        train = self.process_dir(self.train_list)
        # 处理test_id_query.txt
        query = self.process_dir(self.query_list, is_train=False)
        # 处理test_id.txt
        gallery = self.process_dir(self.gallery_list, is_train=False)

        super(VeRiWild, self).__init__(train, query, gallery, **kwargs)

    def process_dir(self, img_list, is_train=True):
        img_list_lines = open(img_list, 'r').readlines()
        dataset = []
        for idx, line in enumerate(img_list_lines):
            line = line.strip()
            vid = line.split('/')[0]
            imgid = line.split('/')[1]
            mask_paths = os.path.join(self.mask_path, vid, imgid+'.png')
            # 返回元组(img_path, vId, camId, viewId, colorId, typeId, maskPath)
            dataset.append((self.imgid2imgpath[imgid], int(vid), self.imgid2camid[imgid],
                            self.imgid2viewId[imgid], self.imgid2modelId[imgid], self.imgid2colorId[imgid], self.imgid2typeId[imgid], mask_paths))  # 元组(imgPath, vid, camId)
        assert len(dataset) == len(img_list_lines)
        return dataset

    def process_vehicle(self, vehicle_info):
        imgid2imgpath = {}  # imgPath
        imgid2vid = {}  # vehicleId
        imgid2camid = {}  # camId
        imgid2viewId = {}  # viewId
        imgid2timeId = {}  # timeId
        imgid2modelId = {}  # manufacturer
        imgid2colorId = {}  # colorId
        imgid2typeId = {}  # typeId
        model_container, color_container, type_container = self.process_model_color_type(vehicle_info)
        cam_container = set()
        time_container = set()
        vehicle_info_lines = open(vehicle_info, 'r').readlines()
        for idx, line in enumerate(vehicle_info_lines[0:]):
            # vid = line.strip().split('/')[0]  # 车辆id
            vid = line.strip().split(';')[0].split('/')[0]  # 车辆id
            imgid = line.strip().split(';')[0].split('/')[1]  # 图片id
            camid = int(line.strip().split(';')[1])  # 相机id
            cam_container.add(camid)
            img_path = osp.join(self.image_dir, vid, imgid + '.jpg')  # 图片path
            viewId = -1  # 无视点信息
            timeId = int(line.strip().split(';')[2][-8:-6])  # 时间属性，将小时作为timeId
            time_container.add(timeId)
            modelId = line.strip().split(';')[3]  # manufacturer,制造商
            colorId = line.strip().split(';')[5]  # colorId
            typeId = line.strip().split(';')[4]  # typeId，车辆类型
            imgid2vid[imgid] = vid
            imgid2camid[imgid] = camid
            imgid2imgpath[imgid] = img_path
            imgid2viewId[imgid] = viewId
            imgid2timeId[imgid] = timeId
            imgid2modelId[imgid] = model_container[modelId]
            imgid2colorId[imgid] = color_container[colorId]
            imgid2typeId[imgid] = type_container[typeId]
        assert len(imgid2vid) == len(vehicle_info_lines)
        return imgid2vid, imgid2camid, imgid2imgpath, imgid2viewId, imgid2timeId, imgid2modelId, imgid2colorId, imgid2typeId

    def process_model_color_type(self, vehicle_info):
        vehicle_info_lines = open(vehicle_info, 'r').readlines()
        model_set = set()
        color_set = set()
        type_set = set()
        for idx, line in enumerate(vehicle_info_lines[0:]):
            modelId = line.strip().split(';')[3]  # manufacturer,制造商
            colorId = line.strip().split(';')[5]  # colorId
            typeId = line.strip().split(';')[4]  # typeId，车辆类型
            model_set.add(modelId)
            color_set.add(colorId)
            type_set.add(typeId)
        model_container = {modId: index + 1 for index, modId in enumerate(model_set)}
        color_container = {colorId: index + 1 for index, colorId in enumerate(color_set)}
        type_container = {typeId: index + 1 for index, typeId in enumerate(type_set)}
        return model_container, color_container, type_container

@DATASET_REGISTRY.register()
class SmallVeRiWild(VeRiWild):
    """VeRi-Wild.
    Small test dataset statistics:
        - identities: 3000.
        - images: 41861.
    """

    def __init__(self, root='datasets', **kwargs):
        dataset_dir = osp.join(root, self.dataset_dir)
        self.query_list = osp.join(dataset_dir, 'train_test_split/test_3000_id_query.txt')
        self.gallery_list = osp.join(dataset_dir, 'train_test_split/test_3000_id.txt')

        super(SmallVeRiWild, self).__init__(root, self.query_list, self.gallery_list, **kwargs)


@DATASET_REGISTRY.register()
class MediumVeRiWild(VeRiWild):
    """VeRi-Wild.
    Medium test dataset statistics:
        - identities: 5000.
        - images: 69389.
    """

    def __init__(self, root='datasets', **kwargs):
        dataset_dir = osp.join(root, self.dataset_dir)
        self.query_list = osp.join(dataset_dir, 'train_test_split/test_5000_id_query.txt')
        self.gallery_list = osp.join(dataset_dir, 'train_test_split/test_5000_id.txt')

        super(MediumVeRiWild, self).__init__(root, self.query_list, self.gallery_list, **kwargs)


@DATASET_REGISTRY.register()
class LargeVeRiWild(VeRiWild):
    """VeRi-Wild.
    Large test dataset statistics:
        - identities: 10000.
        - images: 138517.
    """

    def __init__(self, root='datasets', **kwargs):
        dataset_dir = osp.join(root, self.dataset_dir)
        self.query_list = osp.join(dataset_dir, 'train_test_split/test_10000_id_query.txt')
        self.gallery_list = osp.join(dataset_dir, 'train_test_split/test_10000_id.txt')

        super(LargeVeRiWild, self).__init__(root, self.query_list, self.gallery_list, **kwargs)
