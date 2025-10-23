"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-14 10:00:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-23 14:29:14
FilePath: /rndcode/projects/robot_data_collection/umi/hardware/gripper.py
Description:
"""

import draccus
from dataclasses import dataclass, field


@dataclass
class BaseGripper(draccus.ChoiceRegistry):
    gripper_action_max: float
    gripper_action_min: float
    gripper_width_max: float  # mm
    gripper_width_min: float  # mm

    def get_gripper_width(self, gripper_action: float) -> float:
        """Get the gripper width from gripper action."""
        return (
            self.gripper_width_min
            + (self.gripper_width_max - self.gripper_width_min) * gripper_action
        )

    def get_gripper_action(self, gripper_width: float) -> float:
        """Get the gripper action from gripper width."""
        return (gripper_width - self.gripper_width_min) / (
            self.gripper_width_max - self.gripper_width_min
        )


@BaseGripper.register_subclass("umi_gripper")
@dataclass
class UmiGripper(BaseGripper):
    gripper_action_max: float = field(default=1.0)  #
    gripper_action_min: float = field(default=0.0)  #
    gripper_width_max: float = field(default=85.0)  # mm
    gripper_width_min: float = field(default=0.0)  # mm
    gripper_tag_offset: float = field(default=42.0)  # mm
    gripper_tag_width_factor: float = field(default=127 / 85)


@BaseGripper.register_subclass("wsg_gripper")
@dataclass
class WsgGripper(BaseGripper):
    gripper_action_max: float = field(default=1.0)  #
    gripper_action_min: float = field(default=0.0)  #
    gripper_width_max: float = field(default=110.0)  # mm
    gripper_width_min: float = field(default=0.0)  # mm


if __name__ == "__main__":
    gripper = UmiGripper()
    print(gripper.get_gripper_width(0.5))
    print(gripper.get_gripper_action(60.0))
