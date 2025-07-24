'''
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-24 15:47:38
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-24 16:05:21
FilePath: /rndcode/projects/common/robot_setups/umi/umi_robot_configs.py
Description: 
'''

import numpy as np
from common.constants import (
    ACTION,
    OBS_STATE_PREFIX,
    OBS_IMAGE_PREFIX,
    OBS_STATE_POSE,
    OBS_STATE_JOINT,
    OBS_STATE_GRIPPER,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
)
from common.data_transform_fn import (
    # Outer Wrappers
    DataTransform,
    DictMatchedTransform,
    DictSharedTransform,
    ActionConversionTransform,
    PoseConversionTransform,
    DataTransformConfig,
    RepackDictTransform,
    SplitDictTransform,
    ImagePaddingResize,
    ImageRandomCrop,
    CompositeDataTransform,
    MapDictTransform,
    AddFieldsTransform,
)
from dataclasses import dataclass, field
from common.data_types import PoseControlRepr, RotationRepr
from common.robot_setups.xarm.xarm_robot_configs import RobotConfig
from dataclasses import dataclass, field
from common.data_structs import PolicyFeatureMeta
from common.data_types import FeatureType, RotationRepr, PoseControlRepr
from common.constants import (
    OBS_IMAGE_PREFIX,
    # OBS_STATE_PREFIX,
    OBS_STATE_JOINT,
    OBS_STATE_POSE,
    OBS_STATE_GRIPPER,
    ACTION_PREFIX,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
)
from common.data_types import ActionType
from common.robot_setups.robot_configs import RobotConfig



@RobotConfig.register_subclass("umi")
@dataclass(frozen=True)
class UmiConfig(RobotConfig):
    """
    Single UMI gripper.
    TODO: How to handle different control modes for the same robot, i.e. joint and pose control?
    """

    # ip: str = "192.168.10.239"
    # gripper_ip: str = "192.168.10.240"
    # gripper_port: int = 1000
    # control_class: str = "robot_learning.robot.xarm.control.xarm_wsg_robot.XarmWsgRobot"
    # Observations comming out of this robot config.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{OBS_IMAGE_PREFIX}_{'right_wrist_camera'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            # OBS_STATE_JOINT: PolicyFeatureMeta(
            #     dtype=FeatureType.STATE, shape=(7,), fps=50
            # ),
            # OBS_STATE_POSE: PolicyFeatureMeta(
            #     dtype=FeatureType.STATE, rep=RotationRepr.EULER, shape=(6,), fps=50
            # ),
            # OBS_STATE_GRIPPER: PolicyFeatureMeta(
            #     dtype=FeatureType.STATE, shape=(1,), fps=50
            # ),
        }
    )
    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}": PolicyFeatureMeta(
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
            f"{ACTION_PREFIX}": f"{ACTION_PREFIX}",
        }
    )