'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 18:06:30
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-15 19:33:08
FilePath: /code_new/projects/common/robot_setups/__init__.py
Description: 

'''

from common.robot_setups.robot_configs import (
    SensorFeaturesConfig,
    RobotConfig,
)

# Register new robot configs here.
from common.robot_setups.xarm.xarm_robot_configs import (
    XarmWsgConfig,
    XarmDualConfig,
    XarmWsgJointConfig,
    XarmMobileDualConfig,
    XarmMobileDualMaskConfig,
)

from common.robot_setups.evt.evt_robot_configs import (
    EVT1CArmConfig,
)

from common.robot_setups.robot_setup_configs import (
    RobotSetupConfig,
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
    "RobotSetupConfig",
]
