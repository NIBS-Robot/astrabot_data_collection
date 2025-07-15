'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-07-11 10:56:09
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-11 11:06:49
FilePath: /code/projects/robot_learning/robot_learning/training/sampler/lerobot_dataset_samplers.py
Description: 

TODO: Refact the samplers to be more general and reusable.

1. EpisodeLevelSampler: The label is in the episode metadata.

2. FrameLevelSampler: The label is in the parquet file on every frame.

3. ChunkLevelSampler: sample with breakpoint labels in episode metadata.
- SkillSampler: sample with skill id and quality labels.
'''

# import json
import torch
import logging
from typing import Dict, Any, List
from robot_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset


class EpisodeLevelSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
    ):
        pass

class FrameLevelSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
    ):
        pass

class ChunkLevelSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        filter_pattern: Dict[str, List[Any]],
        shuffle: bool = True,
    ):
        """
        Sample chunk level breakpoint labeling.

        We can predefine some chunk label filters to our needs, 
        for example, skill filtering.

        Args:
            dataset: LeRobotSingleDataset instance.
            filter_pattern: Dictionary of chunk label filters.
                Syntax: {
                    "skill_id": ["skill_id_1", "skill_id_2"],
                    "quality": ["smooth", "medium"]
                }
            shuffle: Whether to shuffle the dataset.
        """
        pass