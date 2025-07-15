'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 18:06:30
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-15 00:11:50
FilePath: /code/policy_learning_pipline/robot_learning/robot/__init__.py
Description: 

'''

from robot_learning.robot.robot_configs import (
    SensorFeaturesConfig,
    RobotConfig,
)

# Register new robot configs here.
from robot_learning.robot.xarm.xarm_robot_configs import (
    XarmWsgConfig,
    XarmDualConfig,
    XarmWsgJointConfig,
    XarmMobileDualConfig,
    XarmMobileDualMaskConfig,
)

from robot_learning.robot.evt.evt_robot_configs import (
    EVT1CArmConfig,
)

__all__ = [
    "SensorFeaturesConfig",
    "RobotConfig",
    "XarmWsgConfig",
    "XarmDualConfig",
    "XarmWsgJointConfig",
    "XarmMobileDualConfig",
    "XarmMobileDualMaskConfig",
    "EVT1CArmConfig",
]
