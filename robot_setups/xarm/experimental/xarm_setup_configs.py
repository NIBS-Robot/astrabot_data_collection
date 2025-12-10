"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-20 20:45:31
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-10 05:00:43
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/experimental/xarm_setup_configs.py
Description:
ChangeLog:

"""

from dataclasses import dataclass, field
from robot_common.data_transform import DataTransformConfig
from robot_common.robot_setups.robot_configs import RobotConfig
from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig

from robot_common.robot_setups.xarm.experimental.xarm_robot_configs import XarmSingleStereoConfig
from robot_common.robot_setups.xarm.experimental.xarm_data_configs import XarmSingleStereoDataCfg




@RobotSetupConfig.register_subclass("xarm_single_stereo")
@dataclass
class XarmSingleStereoSetupConfig(RobotSetupConfig):
    """
    The task config for the xarm with wsg gripper.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmSingleStereoConfig)
    # # External D455 camera. TODO: Deprecate this.
    # ext_sensor: SensorFeaturesConfig = field(
    #     default_factory=lambda: SensorFeaturesConfig(
    #         _obs_features={
    #             f"{OBS_IMAGE_PREFIX}_{'right_eye'}": PolicyFeatureMeta(
    #                 dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
    #             )
    #         }
    #     )
    # )
    data_transform: DataTransformConfig = field(default_factory=XarmSingleStereoDataCfg)
