"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-30 20:20:56
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-18 17:28:57
FilePath: /rndcode/projects/robot_data_collection/umi/utils/data_processor_cfg_v2.py
Description: Configuration for data processor v2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from robot_common.constants import (
    OBS_STATE_PREFIX,
    OBS_STATE_GRIPPER,
)
from robot_data_collection.umi.hardware.gripper import (
    UmiGripper,
    BaseGripper,
)
from robot_data_collection.umi.utils.ik_solver import IKSolver, IKSolverCfg


@dataclass
class ActionOffsetCfg:
    """Configuration for absolute action transformation"""

    enabled: bool = False
    left_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class ActionRelativeProcessingCfg:
    """Configuration for action relative processing"""

    enabled: bool = False
    forward_frames: int = 5
    separate_gripper: bool = True
    width_idx: int = -1
    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())
    abs_state_key: str = f"{OBS_STATE_PREFIX}_{{suffix}}"
    rel_state_key: str = f"{OBS_STATE_PREFIX}_{{suffix}}_wrt_start"
    abs_gripper_width_key: str = f"{OBS_STATE_GRIPPER}_{{suffix}}"


@dataclass
class ActionAbsoluteProcessingCfg:
    """Configuration for action absolute processing"""

    enabled: bool = False
    forward_frames: int = 0
    separate_gripper: bool = True
    width_idx: int = -1
    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())
    abs_state_key: str = f"{OBS_STATE_PREFIX}_{{suffix}}"
    abs_gripper_width_key: str = f"{OBS_STATE_GRIPPER}_{{suffix}}"


@dataclass
class GripperNormalizationCfg:
    """Configuration for gripper width normalization"""

    enabled: bool = False
    if_binary_state: bool = False
    if_binary_action: bool = False

    gripper: BaseGripper = field(default_factory=lambda: UmiGripper())
    gripper_state_range: tuple = field(init=False)
    gripper_action_threshold: float = field(init=False)
    gripper_action_range: tuple = field(init=False)

    def __post_init__(self):
        self.gripper_state_range = (
            self.gripper.gripper_width_min,
            self.gripper.gripper_width_max,
        )
        self.gripper_action_threshold = 0.7
        self.gripper_action_range = (
            self.gripper.gripper_action_min,
            self.gripper.gripper_action_max,
        )


@dataclass
class IkReachabilityCfg:
    """Configuration for IK reachability"""

    enabled: bool = True
    num_processes: int = 5
    solver_cfg: IKSolverCfg = field(
        default_factory=lambda: IKSolverCfg(
            urdf_path="/home/house3/junhao/rndcode/projects/robot_common/robot_setups/xarm/assets/urdf/xarm7.urdf",
            end_effector_link="link7",
        )
    )

    # IK solvers are initialized lazily
    _left_ik_solver: IKSolver | None = field(default=None, init=False, repr=False)
    _right_ik_solver: IKSolver | None = field(default=None, init=False, repr=False)

    @property
    def left_ik_solver(self) -> IKSolver:
        """Lazy initialization of left IK solver"""
        if self._left_ik_solver is None:
            self._left_ik_solver = IKSolver.from_config(self.solver_cfg)
        return self._left_ik_solver

    @property
    def right_ik_solver(self) -> IKSolver:
        """Lazy initialization of right IK solver"""
        if self._right_ik_solver is None:
            self._right_ik_solver = IKSolver.from_config(self.solver_cfg)
        return self._right_ik_solver


@dataclass
class DataProcessorCfg:
    """Main configuration for data processor with optional post-processing methods"""

    force_reprocess: bool = True

    action_offset: ActionOffsetCfg = field(default_factory=ActionOffsetCfg)

    action_relative_processing: ActionRelativeProcessingCfg = field(
        default_factory=ActionRelativeProcessingCfg
    )

    action_absolute_processing: ActionAbsoluteProcessingCfg = field(
        default_factory=ActionAbsoluteProcessingCfg
    )

    gripper_normalization: GripperNormalizationCfg = field(
        default_factory=GripperNormalizationCfg
    )

    ik_reachability: IkReachabilityCfg = field(default_factory=IkReachabilityCfg)

    def __post_init__(self):
        if (
            self.action_absolute_processing.enabled
            and self.action_relative_processing.enabled
        ):
            raise AssertionError(
                "action_absolute_processing and action_relative_processing cannot be enabled at the same time"
            )
