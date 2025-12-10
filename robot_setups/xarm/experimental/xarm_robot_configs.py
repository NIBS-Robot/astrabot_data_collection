"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 21:44:23
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-10 05:40:48
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/experimental/xarm_robot_configs.py
Description:
1. Xarm related configs.
"""

from dataclasses import dataclass, field
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_types import FeatureType, RotationRepr, PoseControlRepr
from robot_common.constants import (
    OBS_IMAGE_PREFIX,
    # OBS_STATE_PREFIX,
    OBS_STATE_JOINT,
    OBS_STATE_POSE,
    OBS_STATE_GRIPPER,
    ACTION_PREFIX,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
)
from robot_common.data_types import ActionType
from robot_common.robot_setups.robot_configs import RobotConfig


# TODO: Dual xarm can be created by using double single xarm configs.
@RobotConfig.register_subclass("xarm_single_stereo")
@dataclass(frozen=True)
class XarmSingleStereoConfig(RobotConfig):
    """
    Single Stereo Xarm.
    
    accelerate launch --num_processes=4 policy_learning/script/train_accelerate_v2.py \
    --steps 120000 \
    --use_ema \
    --policy diffpo_dit \
    --use_relative_action --eval_freq 20 -resample_freq 20 \
    --dataset \
    "/scratch/hsy/data/lerobot/xarm_stereo_1209" \
    --long_horizon_training \
    --load_prompt \
    --robot_setup "xarm_single_stereo" \
    --ignore_feature_keys \
    "observation_images_left_eye" \
    "observation_images_chest" \
    --wandb_project "xarm_stereo" --mlflow \
    --job_name "xarm_stereo_test_run_1209" \
    --dataloader_global_batch_size 128 \
    --dataloader_num_workers 16


CUDA_VISIBLE_DEVICES=2,3 accelerate launch --num_processes=2 policy_learning/script/train_accelerate_v2.py \
--steps 120000 \
--use_ema \
--policy diffpo_dit \
--use_relative_action \
--dataset \
"/scratch/hsy/data/lerobot/xarm_stereo_1209" \
--long_horizon_training \
--robot_setup "xarm_single_stereo" \
--ignore_feature_keys \
"observation_images_left_eye" \
"observation_images_right_eye" \
"observation_images_chest" \
"observation_states_ee_pose_right" \
"observation_states_joint_angle_right" \
--wandb_project "xarm_stereo" --mlflow \
--job_name "xarm_stereo_vision_test_run_1209" \
--dataloader_global_batch_size 128 \
--dataloader_num_workers 32
    """

    # ip_left: str = "192.168.10.239"
    # ip_right: str = "192.168.10.240"
    # control_class: str = "robot_learning.robot.xarm.control.xarm_wsg_robot.XarmWsgRobot"
    # Observations comming out of this robot config.
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            "observation_images_right_bottom_wrist": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            "observation_images_right_top_wrist": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{'right_eye'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{'left_eye'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_IMAGE_PREFIX}_{'chest'}": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=FeatureType.STATE,
                rep=RotationRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(6,),
                fps=50,
            ),
            # TODO: Fix this conflict
            f"observation_states_gripper_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
        }
    )
    # Desired action input to robot.
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                rep_kwargs={
                    "seq": "ZYX",
                    "degrees": False,
                    "euler_in_rpy": True,
                },
                shape=(7,),
                fps=200,
            ),
        }
    )
    # The mapping of the action to the pose to calculate the relative action.
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
        }
    )
