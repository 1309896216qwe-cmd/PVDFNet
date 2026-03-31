# -*- coding: UTF-8 -*-
"""
@Project ：PVNet 
@File    ：polyToMask.py
@IDE     ：PyCharm 
@Author  ：Euphoria-zy
@Description：transform poly to mask
@Date    ：2024/3/30 13:39 
"""

from tqdm import tqdm
import json
import cv2
import numpy as np
import argparse
import os


def poly2mask(polys, classes, shape):
    mask = np.zeros([shape[1], shape[0]], dtype=np.uint8)
    # 通过zip操作将poly坐标与视角对应
    for poly, class_ in zip(polys, classes):
        poly = np.array(poly)  # 二维数组
        poly[:, 0] *= shape[0]  # 宽
        poly[:, 1] *= shape[1]  # 高
        # yolov5 保存坐标时按照左上、右上、左下、右下顺序保存的坐标
        # 第三个点和第四个点的顺序交换，确保顺时针顺序画多边形
        poly = poly[[0, 1, 3, 2], :]
        poly = poly.astype(np.int_)   # 转为int数据
        cv2.fillPoly(mask, [poly], class_+1)   # 在mask上绘制poly多边形，并用class_进行填充
    return mask


def get_metas_dirty(item):
    nori_id = item['uris'][0]
    shape = item['resources'][0]['size']
    shape = [shape['height'], shape["width"]]
    polys_list = item['results']['polys']
    polys = [poly['poly'] for poly in polys_list]
    classes = [int(poly['attr']['side']) for poly in polys_list]
    return nori_id, shape, polys, classes

def mkdir_p(path):
    if not os.path.exists(path):
        os.makedirs(path)

if __name__ == '__main__':
    # python polyToMask.py --json-path ./VeRi/image_train_poly.json --output-path ../mask/VeRi/train
    # python polyToMask.py --json-path ./VeRi/image_test_poly.json --output-path ../mask/VeRi/test
    # python polyToMask.py --json-path ./VeRi/image_query_poly.json --output-path ../mask/VeRi/query
    # python polyToMask.py --json-path ./VehicleId/image_poly.json --output-path ../mask/VehicleId/image
    # python polyToMask.py --json-path ./VeRi-Wild/image_poly.json --output-path ../mask/VeRi-Wild/images --isVeRiWild True
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-path", default="poly.json")
    parser.add_argument("--output-path", default="veri_mask")
    parser.add_argument("--isVeRiWild", default=False)
    args = parser.parse_args()

    with open(args.json_path, "r") as f:
        polygons = json.load(f)
    output_path = args.output_path
    mkdir_p(output_path)

    origin_output = output_path

    for index, item in tqdm(enumerate(polygons)):
        image_name = item["name"]
        vid = item["vid"]
        shape = item["shape"]
        polys = item["poly"]
        classes = item["category"]
        mask = poly2mask(polys, classes, shape)
        image_name = image_name.split('.')[0]
        # veri-wild
        if args.isVeRiWild:
            output_path = os.path.join(origin_output, vid)
            mkdir_p(output_path)
        cv2.imwrite('{}/{}.png'.format(output_path, image_name), mask)  # 将mask保存


