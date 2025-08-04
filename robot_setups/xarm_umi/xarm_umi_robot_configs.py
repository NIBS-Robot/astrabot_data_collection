"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-24 17:04:34
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-30 12:15:25
FilePath: /rndcode/projects/common/robot_setups/xarm_umi/xarm_umi_robot_configs.py
Description:

"""

from robot_common.constants import (
    ACTION_PREFIX,
    OBS_IMAGE_PREFIX,
    RIGHT_SUFFIX,
)
from dataclasses import dataclass, field
from robot_common.data_types import PoseControlRepr, FeatureType
from robot_common.robot_setups.robot_configs import RobotConfig
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_types import ActionType


@RobotConfig.register_subclass("xarm_umi")
@dataclass(frozen=True)
class XarmUmiConfig(RobotConfig):
    """
    Single UMI gripper.
    """

    # UMI has only visual observation.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
        }
    )

    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                shape=(7,),
                fps=75,
            )
        }
    )

    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
        }
    )
