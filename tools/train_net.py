#!/usr/bin/env python
# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import sys

sys.path.append('.')

from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from fastreid.utils.checkpoint import Checkpointer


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


def main(args):
    print("输入参数：", args)
    # 设置参数
    cfg = setup(args)

    if args.eval_only:  # 模型评估阶段
        # 解冻模型参数，重新设置模型参数
        cfg.defrost()
        cfg.MODEL.BACKBONE.PRETRAIN = False
        model = DefaultTrainer.build_model(cfg)  # 构建模型，不会加载cfg权重
        # 加载模型参数
        Checkpointer(model).load(cfg.MODEL.WEIGHTS)  # load trained model

        res = DefaultTrainer.test(cfg, model)
        return res

    trainer = DefaultTrainer(cfg)

    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    # launch 启动分布式训练
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )


# 运行脚本命令：指定数据集，model.device:cuda0
# python3 tools/train_net.py --config-file ./configs/VeRi/sbs_R50-ibn.yml MODEL.DEVICE "cuda:0"
