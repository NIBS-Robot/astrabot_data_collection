"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-25 19:01:20
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-13 15:43:04
FilePath: /rndcode/projects/robot_data_collection/scripts/action_utils.py
Description: This file contains the utils for action conversion at quest-umi

"""

import numpy as np
from robot_common.utils.transform_util import Transform, Rotation
from robot_common.data_types import RotationRepr


def quest_state_to_umi_state(quest_state: np.ndarray) -> np.ndarray:
    """
    Convert the quest state (x, y, z, euler/rotation_6d, gripper_states) in quest gripper frame
    to the umi state (x, y, z, euler/rotation_6d, gripper_states) in umi gripper frame.

    Args:
        quest_state (np.ndarray): The quest state in quest gripper frame.

    Returns:
    """

    # change the quest state to the umi state
    # xarm needs mm.
    quest_state_converted = np.concatenate([quest_state[:3] * 1000.0, quest_state[3:]])
    return quest_state_converted


def umi_state_to_robot_state(
    umi_state: np.ndarray, data_type: str = "quat"
) -> np.ndarray:
    """
    Convert the umi state (x, y, z, euler/rotation_6d, gripper_states) in umi gripper frame
    to the robot state (x, y, z, euler/rotation_6d, gripper_states) in robot gripper frame.
    """
    assert data_type in ["euler", "rotation_6d", "quat", "test"], "Invalid data type"

    if data_type == "euler":
        # change the umi state to tf
        umi_state_translation = umi_state[:3]
        umi_state_rotation = umi_state[3:6]
        tf_umi = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=umi_state_rotation[[2, 1, 0]], degrees=True
            ),
            translation=umi_state_translation,
        )

        # calculate the fix frame transform
        fixed_tf_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
            ),
            translation=np.zeros(3),
        )

        # calculate the robot action with change of frame
        tf_robot = tf_umi * fixed_tf_to_ee.inverse()

        target_robot_ee = tf_robot.to_rep(
            to_rep=RotationRepr.EULER, seq="ZYX", degrees=True, euler_in_rpy=True
        )

        # keep the gripper state
        robot_state = np.concatenate([target_robot_ee, umi_state[6:]])

    elif data_type == "rotation_6d":
        umi_state_translation = umi_state[:3]
        umi_state_rotation = umi_state[3:9]

        # Create transform from umi action using from_rep method
        tf_umi = Transform.from_rep(
            tf=np.concatenate([umi_state_translation, umi_state_rotation]),
            from_rep=RotationRepr.ROTATION_6D,
        )

        # calculate the fix frame transform
        fixed_tf_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
            ),
            translation=np.zeros(3),
        )

        # calculate the robot action with change of frame
        tf_robot = tf_umi * fixed_tf_to_ee.inverse()

        # Convert to rotation_6d representation
        robot_state = tf_robot.to_rep(to_rep=RotationRepr.ROTATION_6D)

        # keep the gripper state
        robot_state = np.concatenate([robot_state, umi_state[9:]])

    elif data_type == "test":
        umi_state_translation = umi_state[:3]
        umi_state_rotation = umi_state[3:9]

        # Create transform from umi action using from_rep method
        tf_umi = Transform.from_rep(
            tf=np.concatenate([umi_state_translation, umi_state_rotation]),
            from_rep=RotationRepr.ROTATION_6D,
        )

        # calculate the fix frame transform
        fixed_tf_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
            ),
            translation=np.zeros(3),
        )

        # calculate the robot action with change of frame
        tf_robot = tf_umi * fixed_tf_to_ee.inverse()

        target_robot_ee = tf_robot.to_rep(
            to_rep=RotationRepr.EULER, seq="ZYX", degrees=True, euler_in_rpy=True
        )

        # keep the gripper state
        robot_state = np.concatenate([target_robot_ee, umi_state[9:]])

    elif data_type == "quat":
        # umi action is in the base frame.
        tf_umi = Transform.from_rep(
            tf=umi_state[:7],
            from_rep=RotationRepr.QUAT,
        )

        # calculate the fix frame transform from the quest frame to the robot frame.
        fixed_tf_to_ee = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=[-90.0, -90.0, -90.0], degrees=True
            ),
            translation=np.zeros(3),
        )

        # calculate the robot action in the base frame
        tf_robot = tf_umi * fixed_tf_to_ee.inverse()

        # Convert to quat representation
        robot_state = tf_robot.to_rep(to_rep=RotationRepr.QUAT)

        # keep the gripper state
        robot_state = np.concatenate([robot_state, umi_state[7:]])

    return robot_state
