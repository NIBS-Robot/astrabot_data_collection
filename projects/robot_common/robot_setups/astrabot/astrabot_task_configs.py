'''
Author: Si-Yuan Huang
Date: 2025-04-11 06:05:49
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-18 11:55:10
FilePath: /code/projects/robot_learning/robot_learning/robot/evt/evt_task_configs.py
Description: EVT series task configs.

'''

from robot_common.robot_setups import RobotSetupConfig
from robot_learning.robot import (
    RobotConfig,
    AstrabotConfig
)
from robot_common.robot_setups.astrabot.astrabot_data_configs import (
    AstrabotDataCfg,
    DataTransformConfig,
)
from dataclasses import dataclass, field


@RobotSetupConfig.register_subclass("Astrabot")
@dataclass
class AstrabotTaskConfig(RobotSetupConfig):
    """
    The task config for the Astrabot arm.
    """
    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=AstrabotConfig)
    data_transform: DataTransformConfig = field(default_factory=AstrabotDataCfg)
