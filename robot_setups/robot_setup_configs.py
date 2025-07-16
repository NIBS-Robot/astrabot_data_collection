"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 11:21:26
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-21 13:18:53
FilePath: /code/policy_learning_pipline/robot_learning/task/task_configs.py
Description:
1. This is currently a simple version to convert the original task config to the new task config.
2. We will need to take planning elements into account in the future.
"""

from typing import Any, Dict
from dataclasses import dataclass, field
from common.data_structs import PolicyFeatureMeta
from common.robot_setups import RobotConfig, SensorFeaturesConfig
import draccus
from common.data_transform_fn import DataTransformConfig
from common.dataset.dataset_utils.utils import (
    task_config_to_dataset_features,
    dataset_to_policy_features,
)  # TODO(code): dataset - where to put this?
# from robot_learning.planning.task.task_manager import TaskManager
# from robot_learning.planning.task.task_metadata import TaskMetadata


@dataclass
class RobotSetupConfig(draccus.ChoiceRegistry):
    """
    Task config:
    - Task metadata identifier.
    - The robot config.
    - The data transform config of this task.
    """

    # # TODO: The unique task identifier.
    task_id: str = field(default_factory=str)
    # The robot config.
    robot: RobotConfig = field(default_factory=RobotConfig)
    # The data transform config of this task.
    data_transform: DataTransformConfig = field(default_factory=DataTransformConfig)

    # TODO: deprecate these fields, left here for backward compatibility.
    name: str = field(default_factory=str)
    description: str = field(default_factory=str)
    ext_sensor: SensorFeaturesConfig | None = None

    @classmethod
    def get_task_config(cls, robot_type: str) -> "RobotSetupConfig":
        """
        Get the task config for the given robot type.
        """
        return cls.get_choice_class(robot_type)()

    @property
    def sensor_features(self) -> Dict[str, PolicyFeatureMeta]:
        """
        The all features including the `observation` and `action` features.
        """
        if self.ext_sensor is None:
            return self.robot.features
        else:
            return {
                **self.ext_sensor.obs_features,
                **self.robot.features,
            }

    @property
    def dataset_features(self) -> Dict[str, Any]:
        """
        The all features including the `observation` and `action` features.
        This can be used to create the dataset feature meta.
        """
        return task_config_to_dataset_features(
            self.sensor_features,
            self.data_transform.sensor_preprocessor,
            convert_to_dataset_meta=True,
        )

    @property
    def policy_features(self) -> Dict[str, PolicyFeatureMeta]:
        """
        The features of the task that can be used to create the policy.
        """
        return dataset_to_policy_features(
            task_config_to_dataset_features(
                self.sensor_features,
                self.data_transform.sensor_preprocessor,
                convert_to_dataset_meta=False,
            ),
            self.data_transform.dataset_postprocessor,
            self.data_transform.model_preprocessor,
        )

    # @property
    # def task_meta(self) -> TaskMetadata:
    #     """
    #     The metadata of the task.

    #     TODO: Update this after the task graph is implemented - getting the task graph from the task id.
    #     """
    #     return TaskManager.get_task_metadata(self.task_id)

    @property
    def actions(self) -> dict[str, PolicyFeatureMeta]:
        """
        The action features of the task.
        """
        return self.robot.actions

    # @property
    # def obs_features(self) -> dict[str, PolicyFeatureMeta]:
    #     """
    #     The observation features of the task.
    #     """
    #     return {**self.ext_sensor.obs_features, **self.robot.obs_features}


# if __name__ == "__main__":
#     task_config = XarmDualConfig()
#     features = task_config.features
#     print(features)
