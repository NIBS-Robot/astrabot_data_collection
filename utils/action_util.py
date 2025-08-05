"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-13 16:49:27
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-13 12:34:44
FilePath: /code/policy_learning_pipline/robot_learning/common/action_util.py
Description: TODO: Legacy version for compatibility with existing code.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from robot_common.utils.transform_util import (
    Transform,
    rotation_from_rep,
    rotation_to_rep,
)
from typing import Optional
from scipy.interpolate import interp1d
from dataclasses import dataclass
from enum import Enum


class ActionType(str, Enum):
    ARM = "arm"
    HEAD = "head"
    BASE = "base"
    # TODO: Add more action types.


@dataclass
class Action:
    def from_rep(self):
        raise NotImplementedError("Subclass must implement this method.")

    def to_rep(self):
        raise NotImplementedError("Subclass must implement this method.")


# TODO(Jihai): try to use dataclass
# Note: Keep this class for now for compatibility with existing code.
# After data_structs.py is implemented and fully tested, we can remove this class.
class PoseGripperAction:
    def __init__(
        self,
        transform: Transform,
        gripper_position: Optional[np.ndarray] = None,  # (Ta, 1) or (1,), in [0, 1]
        # The followings are for 3_pts conversion.
        gripper_scale: Optional[float] = None,
        tcp_offset: Optional[float] = None,
        gripper_offset_scale: Optional[float] = None,
    ):
        """Class for pose control with gripper position actions.
        The action is (rotation, translation, gripper_position).

        Args:
            rotation (Scipy Rotation): Can be initialized from single rot or multiple rots.
            translation (np.ndarray): (3,) or (Ta, 3)
            gripper_position (np.ndarray): (1,) or (Ta, 1), in [0, 1]
        """
        self.transform = transform
        self.gripper_position = gripper_position  # For 3_pts conversion.
        self.gripper_scale = gripper_scale
        self.tcp_offset = tcp_offset
        self.gripper_offset_scale = gripper_offset_scale

    @classmethod
    def from_rep(
        cls,
        action: np.ndarray,
        from_rep: str,
        seq: str = "ZYX",
        degrees: bool = False,
        euler_in_rpy: bool = True,
        gripper_scale: Optional[float] = None,
        tcp_offset: Optional[float] = None,
        gripper_offset_scale: Optional[float] = None,
        **kwargs
    ):
        """Assume gripper position is always the last element of the action.

        Args:
            from_rep (str): in [euler, rotation_6d, 3_pts, quat]
            seq (str, optional): _description_. Defaults to "ZYX".
            degrees (bool, optional): _description_. Defaults to False.
            euler_in_rpy (bool, optional): _description_. Defaults to True.
        """
        # Do not support matrix representation for now.
        assert from_rep != "matrix", "Do not support matrix representation for now."
        if from_rep == "3_pts":
            assert action.shape[-1] == 9, "action must be (n_action_steps, 9) for 3_pts"
            # TODO: Hardcoded for xarm.
            pt_1 = action[..., :3]  # ee_pos
            pt_2 = action[..., 3:6]  # gripper_right
            pt_3 = action[..., 6:9]  # gripper_left
            tfs = Transform.look_at_ee(
                ee_pos=pt_1, center=(pt_2 + pt_3) / 2, y=pt_2 - pt_3
            )  # Tranform class
            # Clip gripper position to [0, 1]
            gripper_position = np.clip(
                1.0 + gripper_offset_scale - np.linalg.norm(pt_2 - pt_3, axis=-1, keepdims=True) / gripper_scale,
                0,
                1,
            )
        else:
            tfs = Transform.from_rep(
                action[..., :-1], from_rep, seq, degrees, euler_in_rpy
            )  # Tranform class
            gripper_position = action[..., -1:]
        # Set action attributes.
        return cls(
            transform=tfs,
            gripper_position=gripper_position,
            gripper_scale=gripper_scale,
            tcp_offset=tcp_offset,
            gripper_offset_scale=gripper_offset_scale,
        )

    def to_rep(
        self,
        to_rep: str,
        seq: str = "ZYX",
        degrees: bool = False,
        euler_in_rpy: bool = True,
        **kwargs
    ):
        """
        Convert to the desired representation.

        Note: Gripper position 0 means the gripper is open; 1 means the gripper is closed.
        """
        if to_rep == "3_pts":
            # TODO: Hardcoded for xarm.
            assert (
                self.gripper_scale is not None and self.tcp_offset is not None
            ), "Gripper scale and tcp offset must be set."
            pt_ee = self.transform.translation
            gripper_r_in_ee_frame = np.zeros_like(self.gripper_position).repeat(
                3, axis=-1
            )  # (Ta, 3)
            # gripper_offset_scale is to avoid the distance between the two grippers becomes zero,
            # leading to the gripper rotation being too sensitive.
            gripper_r_in_ee_frame[..., [1]] = (
                self.gripper_scale / 2 * (1.0 - self.gripper_position + self.gripper_offset_scale)
            )
            gripper_r_in_ee_frame[..., 2] = self.tcp_offset
            pt_gripper_r = self.transform.transform_point(
                gripper_r_in_ee_frame
            )  # Right gripper in world frame
            gripper_r_in_ee_frame[..., 1] *= -1
            pt_gripper_l = self.transform.transform_point(
                gripper_r_in_ee_frame
            )  # Left gripper in world frame
            return np.concatenate([pt_ee, pt_gripper_r, pt_gripper_l], axis=-1)
        else:
            pose_rep = self.transform.to_rep(
                to_rep, seq=seq, degrees=degrees, euler_in_rpy=euler_in_rpy
            )
            # print(pose_rep.shape)
            return np.concatenate([pose_rep, self.gripper_position], axis=-1)

    @classmethod
    def convert(
        cls,
        action: np.ndarray,
        from_rep: str,
        to_rep: str,
        seq: str = "ZYX",
        degrees: bool = False,
        euler_in_rpy: bool = True,
        gripper_scale: Optional[float] = None,
        tcp_offset: Optional[float] = None,
        gripper_offset_scale: Optional[float] = None,
        **kwargs
    ):
        """
        Conversion between action representations: [euler, rotation_6d, 3_pts, quaternion].
        For euler, rotation_6d, quaternion, assume the action is in the order of [translation, rotation, gripper_position].
        For 3_pts, assume the action is in the order of [pt1_xyz, pt2_xyz, pt3_xyz].

        Args:
            action (np.ndarray): _description_
            from_rep (str): _description_
            to_rep (str): _description_
            seq (str, optional): _description_. Defaults to "ZYX".
            degrees (bool, optional): _description_. Defaults to False.
            euler_in_rpy (bool, optional): _description_. Defaults to True.
        """
        return cls.from_rep(
            action,
            from_rep,
            seq=seq,
            degrees=degrees,
            euler_in_rpy=euler_in_rpy,
            gripper_scale=gripper_scale,
            tcp_offset=tcp_offset,
            gripper_offset_scale=gripper_offset_scale,
        ).to_rep(to_rep=to_rep, seq=seq, degrees=degrees, euler_in_rpy=euler_in_rpy)

    def to_relative(self, parent_transform: Transform):
        self.transform = self.transform.to_relative(parent_transform)


    def to_absolute(self, parent_transform: Transform):
        self.transform = self.transform.to_absolute(parent_transform)

    def interpolate(self, action: np.ndarray, interpolation_num: int, inplace: bool = False):
        """Interpolates between actions.
        TODO: Suppo

        Args:
            action (np.ndarray): (action_length, 7) (x, y, z, roll, pitch, yaw, gripper_position)
            interpolation_num (int): # of interpolation points

        Returns:
            np.ndarray: (interpolation_num, 7)
        """
        original_action_steps = action.shape[0]

        output = np.zeros((interpolation_num, 7), dtype=np.float32)
        # Create time points for interpolation
        key_times = np.linspace(0, 1, original_action_steps)
        # Setup rotation interpolation
        key_rots = R.from_euler(seq="ZYX", angles=action[:, [5, 4, 3]], degrees=False)
        rot_slerp = Slerp(key_times, key_rots)

        # Setup translation interpolation
        linear_interp = interp1d(
            key_times, action[:, [0, 1, 2]], axis=0, kind="linear", assume_sorted=True  #
        )
        grip_interp = interp1d(
            key_times, action[:, 6], axis=0, kind="previous", assume_sorted=True  #
        )

        output[:, 3:6] = rot_slerp(np.linspace(0, 1, interpolation_num)).as_euler(
            seq="ZYX", degrees=False
        )[..., ::-1]
        output[:, [0, 1, 2]] = linear_interp(np.linspace(0, 1, interpolation_num))
        output[:, 6] = grip_interp(np.linspace(0, 1, interpolation_num))
        # out_grip = grip_interp(np.linspace(0, 1, interpolation_num))
        return list(output)  # To be appended to action deque.



# ================================ Action representation conversion =================================
def action_9d_to_3pts(
    action: np.ndarray,
    gripper_width: float = 110.0,
    tcp_offset: float = 240.0,
) -> np.ndarray:
    """Convert 6d action to 3 points action.
    The default gripper width and tcp offset are from the Xarm.

    Args:
        action (np.ndarray): (Ta, 10) [translation, rotation_6d, normalized_gripper_width]

    Returns:
        np.ndarray: (action_steps, 9) (ee_pos, gripper_right, gripper_left)
    """
    label_tf = Transform.from_rep(action[..., :9], from_rep="rotation_6d")
    gripper_position = action[..., -1]  # (Ta,)
    points_to_transform = np.zeros((gripper_position.shape[0], 3))  # (Ta, 3)
    points_to_transform[:, 1] = gripper_width / 2 * gripper_position
    points_to_transform[:, 2] = tcp_offset
    pt_1 = action[..., :3]
    pt_2 = label_tf.transform_point(points_to_transform)
    points_to_transform[:, 1] = -gripper_width / 2 * gripper_position
    pt_3 = label_tf.transform_point(points_to_transform)
    action_3pts = np.concatenate([pt_1, pt_2, pt_3], axis=-1)
    return action_3pts


# def action_3pts_to_tf(action: np.ndarray):
#     """
#     Convert 3 points action to 9d action.
#     TODO: Hardcoded for xarm.
#     """
#     pt_1 = action[..., :3]  # ee_pos
#     pt_2 = action[..., 3:6] # gripper_right
#     pt_3 = action[..., 6:9] # gripper_left
#     label_tf = Transform.look_at_ee(
#         ee_pos=pt_1,
#         center=(pt_2 + pt_3) / 2,
#         y=pt_2 - pt_3
#     )
#     return label_tf


# ================================ Interpolate action for deployment =================================
def interpolate_joint_angles_with_gripper(
    action_joint_angles: np.ndarray, interpolation_num: int
) -> np.ndarray:
    """Interpolates between joint angles and gripper position.

    Args:
        action_joint_angles (np.ndarray): (action_length, 8) (joint1, joint2, joint3, joint4, joint5, joint6, joint7, gripper_position)
        interpolation_num (int): # of interpolation points

    Returns:
        np.ndarray: (interpolation_num, 8)
    """
    original_action_steps = action_joint_angles.shape[0]
    output = np.zeros((interpolation_num, 8), dtype=np.float32)
    # Create time points for interpolation
    key_times = np.linspace(0, 1, original_action_steps)
    linear_interp = interp1d(
        key_times, action_joint_angles, axis=0, kind="linear", assume_sorted=True
    )
    output = linear_interp(np.linspace(0, 1, interpolation_num))
    return output.tolist()

def interpolate_smoothing_joint_angles_with_gripper(
    action_joint_angles: np.ndarray, interpolation_num: int, window_length: int = 21, poly_order: int = 3
) -> np.ndarray:
    """Interpolates between joint angles and gripper position with smoothing.

    Args:
        action_joint_angles (np.ndarray): (action_length, 8) (joint1-7, gripper_position)
        interpolation_num (int): # of interpolation points
        window_length (int): Length of the smoothing window (must be odd)
        poly_order (int): Order of polynomial to fit

    Returns:
        np.ndarray: (interpolation_num, 8)
    """
    from scipy.signal import savgol_filter
    
    original_action_steps = action_joint_angles.shape[0]
    
    # First interpolate as before
    key_times = np.linspace(0, 1, original_action_steps)
    linear_interp = interp1d(
        key_times, action_joint_angles, axis=0, kind="linear", assume_sorted=True
    )
    output = linear_interp(np.linspace(0, 1, interpolation_num))
    
    # Apply Savitzky-Golay filter to joint angles only (first 7 columns)
    # We keep the gripper position unfiltered to maintain precise gripper control
    output[:, :7] = savgol_filter(
        output[:, :7], 
        window_length=min(window_length, interpolation_num), 
        polyorder=poly_order, 
        axis=0,
        mode='nearest'
    )
    
    return output.tolist()


def interpolate_action_with_gripper(
    action: np.ndarray,
    interpolation_num: int
) -> np.ndarray:
    """Interpolates between actions.
    TODO: Suppo

    Args:
        action (np.ndarray): (action_length, 7) (x, y, z, roll, pitch, yaw, gripper_position)
        interpolation_num (int): # of interpolation points

    Returns:
        np.ndarray: (interpolation_num, 7)
    """
    original_action_steps = action.shape[0]

    output = np.zeros((interpolation_num, 7), dtype=np.float32)
    # Create time points for interpolation
    key_times = np.linspace(0, 1, original_action_steps)
    # Setup rotation interpolation
    key_rots = R.from_euler(seq="ZYX", angles=action[:, [5, 4, 3]], degrees=False)
    rot_slerp = Slerp(key_times, key_rots)

    # Setup translation interpolation
    linear_interp = interp1d(
        key_times, action[:, [0, 1, 2]], axis=0, kind="linear", assume_sorted=True  #
    )
    grip_interp = interp1d(
        key_times, action[:, 6], axis=0, kind="previous", assume_sorted=True  #
    )

    output[:, 3:6] = rot_slerp(np.linspace(0, 1, interpolation_num)).as_euler(
        seq="ZYX", degrees=False
    )[..., ::-1]
    output[:, [0, 1, 2]] = linear_interp(np.linspace(0, 1, interpolation_num))
    output[:, 6] = grip_interp(np.linspace(0, 1, interpolation_num))
    # out_grip = grip_interp(np.linspace(0, 1, interpolation_num))
    return list(output)  # To be appended to action deque.


def interpolate_action(
    action: np.ndarray, gripper: np.ndarray, interpolation_num: int
) -> np.ndarray:
    """TODO: Legacy code. Interpolates between actions

    Args:
        action (np.ndarray): (action_length, 4, 4)
        interpolation_num (int): # of interpolation points

    Returns:
        np.ndarray: (interpolation_num, 4, 4)
    """
    action = np.array(action)
    gripper = np.array(gripper)
    original_action_steps = len(action)

    output = np.zeros((interpolation_num, 4, 4), dtype=np.float32)
    output[:, 3, 3] = 1.0

    # Create time points for interpolation
    key_times = np.linspace(0, 1, original_action_steps)

    # Setup rotation interpolation
    key_rots = R.from_matrix(action[:, :3, :3])
    rot_slerp = Slerp(key_times, key_rots)

    # Setup translation interpolation
    trans_interp = interp1d(
        key_times, action[:, :3, 3], axis=0, kind="linear", assume_sorted=True
    )

    grip_interp = interp1d(key_times, gripper, axis=0, kind="previous")

    output[:, :3, :3] = rot_slerp(np.linspace(0, 1, interpolation_num)).as_matrix()
    output[:, :3, 3] = trans_interp(np.linspace(0, 1, interpolation_num))
    out_grip = grip_interp(np.linspace(0, 1, interpolation_num))
    return output.tolist(), out_grip.tolist()


def interpolate_transform_with_gripper(
    transforms: np.ndarray,
    interpolation_num: int,
    input_type: str = "euler",
    output_type: str = "euler",
) -> np.ndarray:
    transfrom_wo_gripper = transforms[:, :-1]
    gripper_position = transforms[:, -1].reshape(-1, 1)
    transforms = Transform.convert(
        transfrom_wo_gripper,
        from_rep=input_type,
        to_rep="euler",
        euler_in_rpy=True,
        seq="ZYX",
        degrees=False,
    )

    transforms = np.concatenate([transforms, gripper_position], axis=-1)

    output = np.array(interpolate_action_with_gripper(transforms, interpolation_num))
    gripper_position = output[:, -1].reshape(-1, 1)
    output = Transform.convert(
        output[:, :-1],
        from_rep="euler",
        to_rep=output_type,
        euler_in_rpy=True,
        seq="ZYX",
        degrees=False,
    )
    # Fix undefined variable
    output_with_gripper = np.concatenate([output, gripper_position], axis=-1)
    return output_with_gripper


class ActionInterpolator:
    def __init__(
        self,
        interpolation_num: int,
        use_gripper: bool = True,
        action_rep: str = "euler",
        seq: str = "ZYX",
        degrees: bool = False,
    ):
        """Action interpolator for deployment. Interpolate between actions.

        Args:
            action_horizon (int): Action horizon before interpolation.
            interpolation_num (int): # of interpolation points.
            use_gripper (bool, optional): Whether to use gripper. Defaults to True.
            action_rep (str, optional): Action representation. Defaults to "euler".
            seq (str, optional): Convention for euler angles. Defaults to "ZYX".
            degrees (bool, optional): Whether to use degrees. Defaults to False.
        """
        assert action_rep == "euler", "Only support euler for now."
        self.interpolation_num = interpolation_num
        self.interpolated_steps = np.linspace(0, 1, self.interpolation_num)
        self.use_gripper = use_gripper
        self.action_rep = action_rep
        self.seq = seq
        self.degrees = degrees

    def _interp_tf_gripper(self, action: np.ndarray) -> np.ndarray:
        """Interpolate gripper action.

        Args:
            action (np.ndarray): (action_steps, 7)

        Returns:
            np.ndarray: (interpolation_num, 7)
        """
        original_action_steps = action.shape[0]
        output = np.zeros((self.interpolation_num, 7), dtype=np.float32)
        # Create time points for interpolation
        key_times = np.linspace(0, 1, original_action_steps)
        key_rots = rotation_from_rep(
            action[:, 3:6], from_rep=self.action_rep, seq=self.seq, degrees=self.degrees
        )

        # Setup rotation interpolation
        rot_slerp = Slerp(key_times, key_rots)
        # Setup translation interpolation
        linear_interp = interp1d(
            key_times,
            action[:, [0, 1, 2, 6]],
            axis=0,
            kind="linear",
            assume_sorted=True,
        )
        # Interpolate
        output[:, [0, 1, 2, 6]] = linear_interp(self.interpolated_steps)
        output[:, 3:6] = rotation_to_rep(
            rot_slerp(self.interpolated_steps),
            to_rep=self.action_rep,
            seq=self.seq,
            degrees=self.degrees,
        )
        return output

    def _interp_tf(self, action_tf: np.ndarray) -> np.ndarray:
        """Interpolate tf action.

        Args:
            action (np.ndarray): (action_steps, 6) (x, y, z, roll, pitch, yaw)

        Returns:
            np.ndarray: (interpolation_num, 6)
        """
        # TODO: Test this
        original_action_steps = action_tf.shape[0]
        output = np.zeros((self.interpolation_num, 6), dtype=np.float32)
        # Create time points for interpolation
        key_times = np.linspace(0, 1, original_action_steps)
        key_rots = rotation_from_rep(
            action_tf[:, 3:6],
            from_rep=self.action_rep,
            seq=self.seq,
            degrees=self.degrees,
        )

        # Setup rotation interpolation
        rot_slerp = Slerp(key_times, key_rots)
        # Setup translation interpolation
        trans_interp = interp1d(
            key_times, action_tf[:, :3], axis=0, kind="linear", assume_sorted=True
        )
        # Interpolate
        output[:, :3] = trans_interp(self.interpolated_steps)
        output[:, 3:6] = rotation_to_rep(
            rot_slerp(self.interpolated_steps),
            to_rep=self.action_rep,
            seq=self.seq,
            degrees=self.degrees,
        )
        return output

    def interpolate(self, action: np.ndarray) -> np.ndarray:
        """
        If using gripper, action is (action_steps, 7) (x, y, z, roll, pitch, yaw, gripper_position)
        If not using gripper, action is (action_steps, 6) (x, y, z, roll, pitch, yaw)

        Args:
            action (np.ndarray): (action_steps, 7) or (action_steps, 6)

        Returns:
            np.ndarray: (interpolation_num, 7) or (interpolation_num, 6)
        """
        if self.use_gripper:
            return self._interp_tf_gripper(action)
        else:
            return self._interp_tf(action)


def test():
    # test interp1d
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([1, 2, 3, 4, 5])
    interp = interp1d(x, y, kind="linear")
    print(interp(np.array([2.5])))
    return


if __name__ == "__main__":
    test()
