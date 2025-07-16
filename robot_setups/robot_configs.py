'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-07-15 18:29:07
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-16 12:22:16
FilePath: /code_new/projects/common/robot_setups/robot_configs.py
Description: 

'''
"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 00:48:14
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-06 14:11:24
FilePath: /code/policy_learning_pipline/robot_learning/robot/robot_configs.py
Description:
1. Base Robot configs for all the robots.
2. New robots should inherit from this class, define under the robot folder named `{robot_name}_configs.py`
"""

from dataclasses import dataclass, field, asdict
from common.data_structs import PolicyFeatureMeta
from typing import Dict
import draccus


@dataclass(frozen=True)
class SensorFeaturesConfig:
    """
    A selection of sensor features.

    We can use this class to specify the external sensor features,
    other than the ones built into the robot.

    Robot config is basically an extension of this class.
    """

    # Create and returns an empty dict by default.
    _obs_features: Dict[str, PolicyFeatureMeta] = field(default_factory=lambda: {})

    @property
    def obs_features(self) -> list[PolicyFeatureMeta]:
        return self._obs_features


@dataclass(frozen=True)
class RobotConfig(draccus.ChoiceRegistry, SensorFeaturesConfig):
    # Name of the robot. Will be set automatically in __post_init__().
    name: str = field(default_factory=str)
    # The control class path of the robot. Should be set in the config.
    control_class: str | None = None
    # The action keys of the robot.
    _actions: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)
    # The mapping of the action to the pose to calculate the relative action.
    # When calling relative action conversion during training and inference,
    # these actions will be converted with respect to the specified pose.
    action_relative_to_pose: Dict[str, str] | None = None

    def __post_init__(self):
        try:
            object.__setattr__(self, "name", self.get_choice_name(self.__class__))
        except ValueError:
            print(
                f"[RobotConfig] Robot name must be set in the config. Got {self.name}."
            )

    @property
    def actions(self) -> list[PolicyFeatureMeta]:
        return self._actions

    @property
    def obs_features(self) -> list[PolicyFeatureMeta]:
        """
        Observations, not including actions.
        """
        return self._obs_features

    @property
    def features(self) -> list[PolicyFeatureMeta]:
        """
        Include both observations and actions.
        """
        return {**self._obs_features, **self._actions}

    def build_control_class(self):
        """
        TODO(refactor): Pending test.
        Build the control class from the control_class path string.
        """
        assert self.control_class is not None, "control_class must be set."

        # Import the class from the path
        module_path, class_name = self.control_class.rsplit(".", 1)
        module = __import__(module_path, fromlist=[class_name])
        control_class = getattr(module, class_name)
        return control_class(**asdict(self))
