"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 17:23:06
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-18 17:26:19
FilePath: /code/policy_learning_pipline/robot_learning/common/base_config.py
Description: Simple configs can be regiestered under base config.

"""

from dataclasses import dataclass
import draccus


@dataclass
class BaseConfig(draccus.ChoiceRegistry):
    pass


@dataclass
class BaseClassConfig(BaseConfig):
    _target_: type = None


def make_cls(cls: type):
    return cls.from_pretrained(cls._target_)


def make_cls_from_config(config: BaseConfig):
    return config.from_pretrained(config._target_)
