"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-25 19:01:20
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-07 15:09:37
FilePath: /rndcode/projects/robot_data_collection/scripts/umi_data_utils.py
Description:

"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from robot_common.utils.transform_util import Transform, Rotation
from robot_common.data_types import RotationRepr


def quest_action_to_umi_action(quest_action: np.ndarray) -> np.ndarray:
    """
    Convert the quest action (x, y, z, euler/rotation_6d, gripper_states) in quest gripper frame
    to the umi action (x, y, z, euler/rotation_6d, gripper_states) in umi gripper frame.

    Args:
        quest_action (np.ndarray): The quest action in quest gripper frame.

    Returns:
    """

    # change the quest action to the umi action
    # xarm needs mm.
    quest_action_converted = np.concatenate(
        [quest_action[:3] * 1000.0, quest_action[3:]]
    )
    return quest_action_converted


def umi_action_to_robot_action(
    umi_action: np.ndarray, data_type: str = "quat"
) -> np.ndarray:
    """
    Convert the umi action (x, y, z, euler/rotation_6d, gripper_states) in umi gripper frame
    to the robot action (x, y, z, euler/rotation_6d, gripper_states) in robot gripper frame.
    """
    assert data_type in ["euler", "rotation_6d", "quat", "test"], "Invalid data type"

    if data_type == "euler":
        # change the umi action to tf
        umi_action_translation = umi_action[:3]
        umi_action_rotation = umi_action[3:6]
        tf_umi = Transform(
            rotation=Rotation.from_euler(
                seq="ZYX", angles=umi_action_rotation[[2, 1, 0]], degrees=True
            ),
            translation=umi_action_translation,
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
        robot_action = np.concatenate([target_robot_ee, umi_action[6:]])

    elif data_type == "rotation_6d":
        umi_action_translation = umi_action[:3]
        umi_action_rotation = umi_action[3:9]

        # Create transform from umi action using from_rep method
        tf_umi = Transform.from_rep(
            tf=np.concatenate([umi_action_translation, umi_action_rotation]),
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
        robot_action = tf_robot.to_rep(to_rep=RotationRepr.ROTATION_6D)

        # keep the gripper state
        robot_action = np.concatenate([robot_action, umi_action[9:]])

    elif data_type == "test":
        umi_action_translation = umi_action[:3]
        umi_action_rotation = umi_action[3:9]

        # Create transform from umi action using from_rep method
        tf_umi = Transform.from_rep(
            tf=np.concatenate([umi_action_translation, umi_action_rotation]),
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
        robot_action = np.concatenate([target_robot_ee, umi_action[9:]])

    elif data_type == "quat":
        # umi action is in the base frame.
        tf_umi = Transform.from_rep(
            tf=umi_action[:7],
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
        robot_action = tf_robot.to_rep(to_rep=RotationRepr.QUAT)

        # keep the gripper state
        robot_action = np.concatenate([robot_action, umi_action[7:]])

    return robot_action


def interpolate_gripper_state(data_path: str) -> None:
    """
    Linearly interpolate the gripper state if the gripper state is None.

    Args:
        data_path (str): Path to the folder containing .parquet files.
                         e.g., "data/chunk-000/episode_000001.parquet"

    Notes:
        - Assumes each row's action is a list or ndarray with gripper state as the last element.
        - Saves changes in-place to each .parquet file.
    """
    data_folder = Path(data_path)
    parquet_files = list(data_folder.glob("data/**/*.parquet"))

    for parquet_file in parquet_files:
        df = pd.read_parquet(parquet_file)
        action_columns = [col for col in df.columns if col.startswith("action_")]

        if not action_columns:
            logging.warning(f"No action_* columns found in {parquet_file}")
            continue

        for action_col in action_columns:
            # Extract gripper state as a NumPy array (last element of each action)
            gripper_states = (
                df[action_col]
                .apply(
                    lambda x: x[-1]
                    if isinstance(x, (list, np.ndarray)) and len(x) > 0
                    else np.nan
                )
                .to_numpy(dtype=float)
            )

            none_indices = np.where(np.isnan(gripper_states))[0]
            valid_indices = np.where(~np.isnan(gripper_states))[0]

            if len(none_indices) == 0:
                logging.info(
                    f"No missing gripper states in {parquet_file} for {action_col}"
                )
                continue

            if len(valid_indices) < 2:
                logging.warning(
                    f"Not enough valid gripper states for interpolation in {parquet_file} for {action_col}"
                )
                continue

            # Group consecutive missing indices
            consecutive_groups = []
            if len(none_indices) > 0:
                current_group = [none_indices[0]]
                for i in range(1, len(none_indices)):
                    if none_indices[i] == none_indices[i - 1] + 1:
                        current_group.append(none_indices[i])
                    else:
                        consecutive_groups.append(current_group)
                        current_group = [none_indices[i]]
                consecutive_groups.append(current_group)

            # Interpolation
            for group in consecutive_groups:
                start_idx, end_idx = group[0], group[-1]
                before = valid_indices[valid_indices < start_idx]
                after = valid_indices[valid_indices > end_idx]

                if len(before) == 0 and len(after) == 0:
                    continue
                elif len(before) == 0:
                    gripper_states[group] = gripper_states[after[0]]
                elif len(after) == 0:
                    gripper_states[group] = gripper_states[before[-1]]
                else:
                    b_idx, a_idx = before[-1], after[0]
                    b_val, a_val = gripper_states[b_idx], gripper_states[a_idx]
                    for i, idx in enumerate(group):
                        weight = (idx - b_idx) / (a_idx - b_idx)
                        gripper_states[idx] = b_val + weight * (a_val - b_val)

            # Update actions with new gripper states
            new_actions = []
            for i, action in enumerate(df[action_col]):
                if isinstance(action, (list, np.ndarray)) and len(action) > 0:
                    updated = list(action)
                    updated[-1] = gripper_states[i]
                    new_actions.append(updated)
                else:
                    new_actions.append(action)

            df[action_col] = new_actions
            logging.info(
                f"Interpolated {len(none_indices)} missing gripper states in {parquet_file.name} for {action_col}"
            )

        # Save updated DataFrame
        df.to_parquet(parquet_file, index=False)
