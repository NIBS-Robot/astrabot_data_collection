"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-29 19:37:10
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-29 20:42:08
FilePath: /rndcode/projects/robot_data_collection/umi/utils/data_processor_cfg.py
Description: Configuration for data processor

"""

from pathlib import Path
from dataclasses import dataclass, field
from robot_common.constants import (
    RIGHT_SUFFIX,
    OBS_STATE_PREFIX,
    OBS_STATE_GRIPPER,
)
from robot_data_collection.umi.hardware.gripper import (
    UmiGripper,
    BaseGripper,
)
from robot_data_collection.umi.utils.ik_solver import IKSolver, IKSolverCfg


@dataclass
class ActionRightOffsetCfg:
    """Configuration for absolute action_right transformation"""

    enabled: bool = False
    x_offset: float = 0.0
    y_offset: float = 0.0
    z_offset: float = 0.0


@dataclass
class ActionRightRelativeProcessingCfg:
    """Configuration for action_right relative processing"""

    enabled: bool = False
    width_idx: int = -1
    out_column1: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}"
    out_column2: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}_wrt_start"
    forward_frames: int = 5
    separate_gripper: bool = True
    gripper_column1: str = f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}"


@dataclass
class ActionRightAbsoluteProcessingCfg:
    """Configuration for action_right absolute processing"""

    enabled: bool = False
    width_idx: int = -1
    out_column: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}"
    forward_frames: int = 1
    separate_gripper: bool = True
    gripper_column: str = f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}"


@dataclass
class GripperNormalizationCfg:
    """Configuration for gripper width normalization"""

    enabled: bool = True
    if_binary_state: bool = False
    only_flip_action: bool = True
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
    ik_solver: IKSolver = field(
        default_factory=lambda: IKSolver.from_config(
            IKSolverCfg(
                urdf_path=Path(
                    "projects/robot_common/robot_setups/xarm/assets/urdf/xarm7.urdf"
                ),
                end_effector_link="link7",
            )
        )
    )


@dataclass
class DataProcessorCfg:
    """Main configuration for data processor with optional post-processing methods"""

    # Data loading
    force_reprocess: bool = True

    # Post-processing configurations
    action_right_offset: ActionRightOffsetCfg = field(
        default_factory=ActionRightOffsetCfg
    )

    action_right_relative_processing: ActionRightRelativeProcessingCfg = field(
        default_factory=ActionRightRelativeProcessingCfg
    )

    action_right_absolute_processing: ActionRightAbsoluteProcessingCfg = field(
        default_factory=ActionRightAbsoluteProcessingCfg
    )

    gripper_normalization: GripperNormalizationCfg = field(
        default_factory=GripperNormalizationCfg
    )

    ik_reachability: IkReachabilityCfg = field(default_factory=IkReachabilityCfg)

    # Additional processing can be added here as new dataclass fields

    def __post_init__(self):
        if (
            self.action_right_absolute_processing.enabled
            and self.action_right_relative_processing.enabled
        ):
            raise AssertionError(
                "action_right_absolute_processing and action_right_relative_processing cannot be enabled at the same time"
            )
