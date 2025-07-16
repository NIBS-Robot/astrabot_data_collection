"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-20 20:45:31
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-18 03:52:50
FilePath: /code/projects/robot_learning/robot_learning/robot/xarm/xarm_task_configs.py
Description:
ChangeLog:

"""

from robot_learning.planning.task import RobotSetupConfig
from robot_learning.robot import (
    RobotConfig,
    SensorFeaturesConfig,
    XarmWsgConfig,
    XarmWsgJointConfig,
    XarmDualConfig,
    XarmMobileDualConfig,
    XarmMobileDualMaskConfig,
)
from robot_learning.robot.xarm.xarm_data_configs import (
    XarmDataCfg,
    XarmDualDataCfg,
    XarmJointDataCfg,
    XarmMobileDualDataCfg,
    XarmMobileDualMaskDataCfg,
    DataTransformConfig,
    XarmDualPI0DataCfg,
    XarmMobileDualPI0JaxDataCfg,
)
from robot_learning.common.data_structs import (
    PolicyFeatureMeta,
)
from robot_learning.common.data_types import FeatureType
from robot_learning.common.constants import OBS_IMAGE_PREFIX
from dataclasses import dataclass, field


@RobotSetupConfig.register_subclass("xarm_wsg")
@dataclass
class XarmWsgTaskConfig(RobotSetupConfig):
    """
    The task config for the xarm with wsg gripper.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmWsgConfig)
    # External D455 camera.
    ext_sensor: SensorFeaturesConfig = field(
        default_factory=lambda: SensorFeaturesConfig(
            _obs_features={
                f"{OBS_IMAGE_PREFIX}_{'d455'}": PolicyFeatureMeta(
                    dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
                )
            }
        )
    )
    # Dataflow pipeline config.
    data_transform: DataTransformConfig = field(default_factory=XarmDataCfg)


@RobotSetupConfig.register_subclass("xarm_wsg_joint")
@dataclass
class XarmWsgJointTaskConfig(RobotSetupConfig):
    """
    The task config for the xarm with wsg gripper.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmWsgJointConfig)
    # External D455 camera.
    ext_sensor: SensorFeaturesConfig = field(
        default_factory=lambda: SensorFeaturesConfig(
            _obs_features={
                f"{OBS_IMAGE_PREFIX}_{'d455'}": PolicyFeatureMeta(
                    dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
                )
            }
        )
    )
    # Dataflow pipeline config.
    data_transform: DataTransformConfig = field(default_factory=XarmJointDataCfg)


@RobotSetupConfig.register_subclass("xarm_dual")
@dataclass
class XarmDualTaskConfig(RobotSetupConfig):
    """
    The task config for the xarm with wsg gripper.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmDualConfig)
    # External D455 camera.
    ext_sensor: SensorFeaturesConfig = field(
        default_factory=lambda: SensorFeaturesConfig(
            _obs_features={
                f"{OBS_IMAGE_PREFIX}_{'right_eye'}": PolicyFeatureMeta(
                    dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
                )
            }
        )
    )
    data_transform: DataTransformConfig = field(default_factory=XarmDualDataCfg)


@RobotSetupConfig.register_subclass("xarm_mobile_dual")
@dataclass
class XarmMobileDualTaskConfig(RobotSetupConfig):
    """
    The task config for the xarm with wsg gripper.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmMobileDualConfig)
    # External D455 camera.
    data_transform: DataTransformConfig = field(default_factory=XarmMobileDualDataCfg)


@RobotSetupConfig.register_subclass("xarm_mobile_dual_mask")
@dataclass
class XarmMobileDualMaskTaskConfig(RobotSetupConfig):
    """
    The task config for the xarm with wsg gripper.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmMobileDualMaskConfig)
    # External D455 camera.
    data_transform: DataTransformConfig = field(
        default_factory=XarmMobileDualMaskDataCfg
    )


@RobotSetupConfig.register_subclass("xarm_dual_pi0jax")
@dataclass
class XarmDualPI0JaxTaskConfig(RobotSetupConfig):
    """
    The task config for the dual xarm with xarm gripper and pi0jax policy.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmDualConfig)
    # External D455 camera.
    ext_sensor: SensorFeaturesConfig = field(
        default_factory=lambda: SensorFeaturesConfig(
            _obs_features={
                f"{OBS_IMAGE_PREFIX}_{'head'}": PolicyFeatureMeta(
                    dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
                )
            }
        )
    )
    data_transform: DataTransformConfig = field(default_factory=XarmDualPI0DataCfg)


@RobotSetupConfig.register_subclass("xarm_mobile_dual_pi0jax")
@dataclass
class XarmMobileDualPI0JaxTaskConfig(RobotSetupConfig):
    """
    The task config for the mobile dual xarm with xarm gripper and pi0jax policy.
    """

    # Default to xarm_wsg config.
    robot: RobotConfig = field(default_factory=XarmMobileDualConfig)

    data_transform: DataTransformConfig = field(
        default_factory=XarmMobileDualPI0JaxDataCfg
    )
