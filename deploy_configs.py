"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-19 15:57:35
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-20 16:09:19
FilePath: /code/policy_learning_pipline/robot_learning/deployment/deploy_configs.py
Description:
"""

import draccus
# import json
import os
import torch
from dataclasses import dataclass
# from robot_planning.task.task_configs import RobotSetupConfig
from policy_learning.training.train_configs import TrainPipelineConfig
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.training.train_configs import TRAIN_CONFIG_NAME
from common.data_structs import PolicyFeatureMeta
from common.utils.utils_fn import (
    auto_select_torch_device,
    is_torch_device_available,
    # is_amp_available,
)
import logging
# from robot_planning.task.task_setup_configs import DataTransformConfig
from common.data_transform_fn import DataTransformConfig
from typing import Dict


@dataclass
class DeployPipelineConfig:
    """
    Config for the policy deployment pipeline.
    """

    pretrained_policy_path: str

    pretrained_policy: PreTrainedConfig | None = None
    device: str | torch.device | None = None

    # Number of action steps to execute.\
    n_obs_steps: int | None = None
    n_action_steps: int | None = None
    chunk_size: int | None = None
    action_interpolation: int | None = None
    use_relative_action: bool | None = None
    action_relative_to_pose: Dict[str, str] | None = None

    norm_images: bool = True  # Pre normalize the images to [0, 1]

    data_transform: DataTransformConfig | None = None

    # Data retrieval latency in seconds.
    data_retrieval_latency: float = 0

    # policy_features: Dict[str, PolicyFeatureMeta] | None = None
    sensor_features: Dict[str, PolicyFeatureMeta] | None = None

    prompt: str | None = None

    def __post_init__(self):
        # check pretrained policy path, cuz we are initializing from pretrained policy path.
        assert (
            self.pretrained_policy_path is not None
        ), "pretrained_policy_path must be provided"

        # init policy config
        self.pretrained_policy_path = os.path.expanduser(self.pretrained_policy_path)
        self.pretrained_policy = PreTrainedConfig.from_pretrained(
            pretrained_name_or_path=self.pretrained_policy_path
        )
        self.pretrained_policy.pretrained_path = self.pretrained_policy_path

        # init task config
        train_config_path = os.path.join(self.pretrained_policy_path, TRAIN_CONFIG_NAME)
        train_cfg = draccus.parse(TrainPipelineConfig, train_config_path)
        self.data_transform = train_cfg.task.data_transform

        # init device
        self.device = self.pretrained_policy.device if not self.device else self.device
        if not self.device or not is_torch_device_available(self.device):
            auto_device = auto_select_torch_device()
            logging.warning(
                f"Device '{self.device}' is not available. Switching to '{auto_device}'."
            )
            self.device = auto_device.type

        # init n_action_steps
        # We can override the n_action_steps in the pretrained policy.
        # If not provided, use the n_action_steps in the pretrained policy.
        if self.n_action_steps is None:
            self.n_action_steps = self.pretrained_policy.n_action_steps

        # init n_obs_steps
        if self.n_obs_steps is None:
            self.n_obs_steps = self.pretrained_policy.n_obs_steps

        # init chunk_size
        if self.chunk_size is None:
            self.chunk_size = self.pretrained_policy.chunk_size

        # init use_relative_action
        self.use_relative_action = self.pretrained_policy.use_relative_action
        self.action_relative_to_pose = train_cfg.task.robot.action_relative_to_pose

        # init policy features
        self.sensor_features = train_cfg.task.sensor_features
        # self.dataset_features = train_cfg.task.dataset_features

        logging.info("====================================================")
        logging.info("Deploy Brief:")
        logging.info(f"Pretrained policy path: {self.pretrained_policy_path}")
        logging.info(f"Device: {self.device}")
        logging.info(f"n_action_steps: {self.n_action_steps}")
        logging.info(f"n_obs_steps: {self.n_obs_steps}")
        logging.info(f"chunk_size: {self.chunk_size}")
        logging.info(f"Use relative action: {self.use_relative_action}")
        logging.info(f"Action relative to pose: {self.action_relative_to_pose}")
        logging.info("====================================================")

    # @property
    # def policy_features(self):
    #     return self.task.policy_features

    # @property
    # def dataset_features(self):
    #     return self.task.dataset_features

    # @property
    # def sensor_features(self):
    #     return self.task.sensor_features

    # @property
    # def action_features(self):
    #     return self.task_config.action_features


if __name__ == "__main__":
    cfg = DeployPipelineConfig(
        pretrained_policy_path="/home/qtus/test_model/080000/pretrained_model/"
    )
    print(cfg)
