"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-11 11:23:08
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-11 17:43:30
FilePath: /code/policy_learning_pipline/robot_learning/common/data_structs.py
Description:
# TODO: import of this file is slow. we may need some other way to import this file.
1. This file includes all the data structures for the policy, including:
    - Observation
    - Action, with multiple representations and action processing methods.
    - PolicyFeatureMeta
"""
import torch
import numpy as np
from robot_common.data_types import (
    FeatureType,
    PoseControlRepr,
    RotationRepr,
    ActionType,
    ActionRelativity,
)
from dataclasses import dataclass
from typing import Union, Any, Optional, Dict
from robot_common.utils.transform_util import Transform


@dataclass
class DictStruct:
    """
    Enables key indexing to the class.
    """

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


# ================================ Observation Representations =================================
@dataclass
class ObservationDict(DictStruct):
    """
    A batch of Observation as the input to the policy.
    """

    image: Optional[Dict[str, np.ndarray] | Dict[str, torch.Tensor]] = None
    state: Optional[Dict[str, np.ndarray] | Dict[str, torch.Tensor]] = None
    action: Optional[Dict[str, np.ndarray] | Dict[str, torch.Tensor]] = None
    prompt: Optional[Dict[str, np.ndarray] | Dict[str, torch.Tensor]] = None


# ================================ Model_output Structs =================================
@dataclass
class ActionPredictionOutput(DictStruct):
    """
    Model output struct for the policy.
    """
    action: torch.Tensor
    action_meta: Optional[Dict[str, Any]] = None


# ================================ Feature Structs =================================
@dataclass
class PolicyFeatureMeta(DictStruct):
    """
    Feature meta struct for the policy.
    """

    shape: tuple[int, ...] = None
    dtype: FeatureType | ActionType | str = None
    fps: int | None = None
    rep: RotationRepr | PoseControlRepr | None = None
    compose: Dict[str, "PolicyFeatureMeta"] | None = None


# ================================ Action Structs =================================
# Handles the conversion between different action representations.
@dataclass
class BaseAction:
    """
    Base class for all actions.
    """

    @classmethod
    def from_rep(cls, action: Union[np.ndarray, list], **kwargs) -> "BaseAction":
        """
        Call this method to convert action from array representation to Action class.
        Defaults to save the action as a numpy array.
        """
        raise NotImplementedError("Subclass must implement this method.")

    def to_rep(self, **kwargs) -> np.ndarray:
        """
        Call this method to convert Action class to array representation.
        defaults to return the aciton.value
        """
        raise NotImplementedError("Subclass must implement this method.")

    def interpolate(self, interpolation_num: int) -> np.ndarray:
        raise NotImplementedError("Subclass must implement this method.")


@dataclass
class GripperAction(BaseAction):
    """
    Class for gripper action in [0, 1];
    Including gripper configs for 3_pts conversion.
    """

    position: np.ndarray  # (1,) or (Ta, 1)
    # For 3_pts / 4pts conversion.
    gripper_width: float = None
    tcp_offset: float = None
    gripper_width_offset_scale: float = None

    @classmethod
    def from_rep(cls, action: Union[np.ndarray, list], **kwargs) -> "GripperAction":
        return cls(position=np.array(action), **kwargs)

    def to_rep(self, **kwargs) -> np.ndarray:
        return self.position

    def interpolate(self, interpolation_num: int) -> np.ndarray:
        """
        Interpolate the gripper position.
        """
        return np.linspace(0, 1, interpolation_num)


@dataclass
class DexAction(BaseAction):
    """
    What if we use dex hand one day.
    """

    pass


@dataclass
class PoseGripperAction(BaseAction):
    pose: Transform
    eef: Union[GripperAction, DexAction]

    @classmethod
    def from_rep(
        cls, action: np.ndarray, *, from_rep: Union[str, PoseControlRepr], **kwargs
    ) -> "PoseGripperAction":
        """Assume gripper position is always the last element of the action.

        Args:
            from_rep (str): in [euler, rotation_6d, 3_pts, quat]
            kwargs: additional kwargs for the conversion.
                - kwargs specific to RotationRepr.EULER:
                    - seq (str, optional): convention for euler angles.
                        None for quat and matrix. Defaults to None.
                    - degrees (bool, optional): Whether euler angles are in degrees.
                        Defaults to None.
                    - euler_in_rpy (bool, optional): Whether euler angles in the arrary
                        are in rpy order. Defaults to True.
                        - If True, the transform should be in [x, y, z, X, Y, Z] order.
                        - If False, the rotation should match the seq order.
                        - E.g. for seq="ZYX", the transform should be in [x, y, z, Z, Y, X] order.
                - kwargs specific to RotationRepr.THREE_POINTS:
                    - gripper_scale: float
                    - tcp_offset: float
                    - gripper_offset_scale: float
        """
        # Do not support matrix representation for now.
        assert from_rep != "matrix", "Do not support matrix representation for now."
        match from_rep:
            case PoseControlRepr.THREE_POINTS:
                # TODO: Experimental repr for xarm.
                assert (
                    action.shape[-1] == 9
                ), "action must be (n_action_steps, 9) for 3_pts"
                # a transform determined by three points in Euclidean space.
                pt_1 = action[..., 0:3]  # ee_pos
                pt_2 = action[..., 3:6]  # gripper_right
                pt_3 = action[..., 6:9]  # gripper_left
                tfs = Transform.look_at_ee(
                    ee_pos=pt_1,
                    center=(pt_2 + pt_3) / 2, y=pt_2 - pt_3
                )  # Tranform class
                # Clip gripper position to [0, 1]
                eef_action = GripperAction(
                    position=np.clip(
                        1.0 + kwargs["gripper_offset_scale"] - np.linalg.norm(pt_2 - pt_3, axis=-1, keepdims=True) / kwargs["gripper_width"],
                        0,
                        1,
                    ),
                    gripper_width=kwargs["gripper_width"],
                    tcp_offset=kwargs["tcp_offset"],
                    gripper_width_offset_scale=kwargs["gripper_width_offset_scale"],
                )
            case PoseControlRepr.FOUR_POINTS:
                assert action.shape[-1] == 12, "action must be (n_action_steps, 12) for 4_pts"
                raise NotImplementedError("4_pts is not implemented yet.")
            case _:
                tfs = Transform.from_rep(
                    action[..., :-1], from_rep=from_rep, **kwargs
                )  # Tranform class
                eef_action = GripperAction(
                    position=action[..., -1:],
                )
        # Set action attributes.
        return cls(pose=tfs, eef=eef_action)

    def to_rep(
        self,
        to_rep: Union[str, PoseControlRepr],
        # seq: str="ZYX",
        # degrees: bool=False,
        # euler_in_rpy: bool=True,
        **kwargs,
    ) -> np.ndarray:
        """
        Convert to the desired representation.

        Note: Gripper position 0 means the gripper is open; 1 means the gripper is closed.

        kwargs specific to RotationRepr.EULER:
                seq (str, optional): convention for euler angles.
                    None for quat and matrix. Defaults to None.
                degrees (bool, optional): Whether euler angles are in degrees. Defaults to None.
                euler_in_rpy (bool, optional): Whether euler angles in the arrary are in rpy order. Defaults to True.
                    If True, the transform should be in [x, y, z, X, Y, Z] order.
                    If False, the rotation should match the seq order.
                    E.g. for seq="ZYX", the transform should be in [x, y, z, Z, Y, X] order.
            kwargs specific to RotationRepr.THREE_POINTS:
                gripper_scale: float
                tcp_offset: float
                gripper_offset_scale: float
        """
        match to_rep:
            case PoseControlRepr.THREE_POINTS:
                # TODO: Hardcoded for xarm.
                # assert self.gripper_scale is not None and self.tcp_offset is not None, "Gripper scale and tcp offset must be set."
                pt_ee = self.pose.translation
                gripper_r_in_ee_frame = np.zeros_like(self.eef.position).repeat(
                    3, axis=-1
                )  # (Ta, 3)
                # gripper_offset_scale is to avoid the distance between the two grippers becomes zero,
                # leading to the gripper rotation being too sensitive.
                gripper_r_in_ee_frame[..., [1]] = (
                    self.eef.gripper_width / 2 * (
                        1.0 - self.eef.position + self.eef.gripper_width_offset_scale
                    )
                )
                gripper_r_in_ee_frame[..., 2] = self.eef.tcp_offset
                pt_gripper_r = self.pose.transform_point(
                    gripper_r_in_ee_frame
                )  # Right gripper in world frame
                gripper_r_in_ee_frame[..., 1] *= -1
                pt_gripper_l = self.pose.transform_point(
                    gripper_r_in_ee_frame
                )  # Left gripper in world frame
                return np.concatenate(
                    [pt_ee, pt_gripper_r, pt_gripper_l],
                    axis=-1,
                    dtype=np.float32
                )
            case _:
                pose_rep = self.pose.to_rep(to_rep, **kwargs)
                eef_rep = self.eef.to_rep(**kwargs)
                # print(pose_rep.shape)
                return np.concatenate(
                    [pose_rep, eef_rep],
                    axis=-1,
                    dtype=np.float32
                )

    @classmethod
    def convert(
        cls,
        action: np.ndarray,
        *,
        from_rep: Union[str, PoseControlRepr],
        to_rep: Union[str, PoseControlRepr],
        **kwargs,
    ) -> np.ndarray:
        """
        Conversion between action representations: [euler, rotation_6d, 3_pts, quaternion].
        For euler, rotation_6d, quaternion, assume the action is in the order of [translation, rotation, gripper_position].
        For 3_pts, assume the action is in the order of [pt1_xyz, pt2_xyz, pt3_xyz].

        - Get relative action during training: action.to_relative(parent_transform).to_rep(to_rep)
        - Get absolute action during deployment: action.to_absolute(parent_transform).to_rep(to_rep)
        - Recover abs action, interpolate and convert to numpy:
            action.to_absolute(parent_transform).interpolate(interpolation_num).to_rep(to_rep)

        Args:
            action (np.ndarray): _description_
            from_rep (str): _description_
            to_rep (str): _description_
            kwargs specific to RotationRepr.EULER:
                seq (str, optional): convention for euler angles.
                    None for quat and matrix. Defaults to None.
                degrees (bool, optional): Whether euler angles are in degrees. Defaults to None.
                euler_in_rpy (bool, optional): Whether euler angles in the arrary are in rpy order. Defaults to True.
                    If True, the transform should be in [x, y, z, X, Y, Z] order.
                    If False, the rotation should match the seq order.
                    E.g. for seq="ZYX", the transform should be in [x, y, z, Z, Y, X] order.
            kwargs specific to RotationRepr.THREE_POINTS:
                gripper_scale: float
                tcp_offset: float
                gripper_offset_scale: float
        """
        return cls.from_rep(action, from_rep=from_rep, **kwargs).to_rep(
            to_rep=to_rep, **kwargs
        )

    def convert_relativity(
        self, *, relativity: ActionRelativity | str, parent_transform: Transform
    ):
        """
        Convert the action to the desired relativity.
        """
        match relativity:
            case ActionRelativity.RELATIVE:
                self.to_relative(parent_transform)
            case ActionRelativity.ABSOLUTE:
                self.to_absolute(parent_transform)
            case _:
                raise ValueError(f"Invalid relativity: {relativity}")

    def to_relative(self, parent_transform: Transform):
        """
        *In place* conversion from absolute to relative action.
        """
        self.pose = self.pose.to_relative(parent_transform)
        # print(self.pose)

    def to_absolute(self, parent_transform: Transform):
        """
        In place conversion from relative to absolute action.
        """
        self.pose = self.pose.to_absolute(parent_transform)

    def interpolate(
        self, interpolation_num: int, to_rep: Union[str, PoseControlRepr], **kwargs
    ) -> np.ndarray:
        """
        TODO(Refactor): Interpolate the action.
        """
        raise NotImplementedError("Subclass must implement this method.")


# @dataclass
# class DualArmAction(BaseAction):
#     arm_left: SingleArmAction
#     arm_right: SingleArmAction

#     @classmethod
#     def from_rep(cls, action: np.ndarray, **kwargs):
#         return cls(
#             **kwargs)

#     def from_dict(cls, action_dict: Dict, action_compose):
#         return cls(
#             **action_dict
#         )

#     def to_rep(self, to_rep, action_compose, **kwargs):
#         return

# # ================================ Action composition =================================
# @dataclass
# class JointAction(BaseAction):
#     value: np.ndarray
#     # joint_dim: int
#     # joint_name: list[str]

#     @classmethod
#     def from_rep(cls, action: np.ndarray, **kwargs):
#         return cls(
#             joint_cmd=action, # (T, J)
#             # joint_dim=action.shape[-1],
#             # joint_name=kwargs.get("joint_name", "")
#         )

# @dataclass
# class HeadAction(BaseAction):
#     pass


# @dataclass
# class WholeBodyAction(BaseAction):
#     arms: DualArmAction
#     waist: JointAction
#     head: HeadAction
#     base: BaseAction
