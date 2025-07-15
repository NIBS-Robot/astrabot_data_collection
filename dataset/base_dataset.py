'''
Author: Si-Yuan Huang
Date: 2025-04-25 22:52:29
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-05-03 00:27:41
FilePath: /code/projects/robot_learning/robot_learning/dataset/base_dataset.py
Description: 
ChangeLog: 

'''
from typing import Dict

import torch
import torch.nn
# from robot_learning.policy.modules.normalize.normalizer import LinearNormalizer


class BaseDataset(torch.utils.data.Dataset):
    def get_validation_dataset(self) -> 'BaseDataset':
        # return an empty dataset by default
        return BaseDataset()

    def get_normalizer(self, **kwargs):
        raise NotImplementedError()

    def get_all_actions(self) -> torch.Tensor:
        raise NotImplementedError()

    def get_episode(
        self,
        episode: int,
        keys = None
    ):
        return

    def get_episode_frame(
        self,
        episode: int,
        frame: int,
        keys: str=None
    ):
        return NotImplementedError()

    def __len__(self) -> int:
        raise NotImplementedError()
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        output:
            obs: 
                key: T, *
            action: T, Da
        """
        raise NotImplementedError()
