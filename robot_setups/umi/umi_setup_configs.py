'''
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-24 15:47:04
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-24 16:00:01
FilePath: /rndcode/projects/common/robot_setups/umi/umi_setup_configs.py
Description: 
'''
from common.robot_setups.xarm.xarm_setup_configs import RobotSetupConfig
from common.robot_setups.umi.umi_robot_configs import UmiConfig
from common.robot_setups.umi.umi_data_configs import UmiDataCfg
from common.robot_setups.umi.umi_data_configs import DataTransformConfig
from common.robot_setups.umi.umi_robot_configs import RobotConfig
from dataclasses import dataclass, field


@RobotSetupConfig.register_subclass("umi")
@dataclass
class UmiSetupConfig(RobotSetupConfig):
    """
    The task config for the xarm with UMI gripper.
    """

    robot: RobotConfig = field(default_factory=UmiConfig)
    data_transform: DataTransformConfig = field(default_factory=UmiDataCfg)
    