"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-24 11:01:56
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-24 12:00:48
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/configs/data_preprocessor_cfg.py
Description: Configuration for data preprocessor

"""

from __future__ import annotations

from dataclasses import dataclass
from robot_data_collection.umi.dataset.configs.data_cfg import BaseDataCfg


# Data Frame Alignment
@dataclass
class DataFrameAlignmentCfg:
    """Configuration for data frame alignment"""

    pass


# Gripper Width Detection
@dataclass
class GripperWidthDetectionCfg:
    """Configuration for gripper width detection"""

    pass


@dataclass
class DataPreProcessorCfg(BaseDataCfg):
    """Configuration for data preprocessor"""

    force_reprocess: bool = True

    # data frame alignment

    # gripper width detection
