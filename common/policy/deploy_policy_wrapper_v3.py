'''
Author: Si-Yuan Huang
Date: 2024-12-17 22:47:46
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-06 21:33:24
FilePath: /rndcode/projects/robot_policy_deploy/common/policy/deploy_policy_wrapper_v3.py
Description:
TODO: This is for v3 deployment code, still implementing.
- More flexible handling of the output postprocessing, including the relativity conversion.
- The action interpolation is now handled inside of the policy, rather than the action buffer.
'''

import time
import math
import torch
# import threading
import numpy as np
from typing import Dict
from robot_common.data_types import FeatureType
from robot_common.constants import PROMPT_PREFIX
from robot_policy_deploy.deploy_configs_v3 import (
    SinglePolicyDeployConfig,
)
from robot_common.utils.pytorch_util import dict_apply
from policy_learning.policy.factory import make_policy
from robot_common.utils.transform_util import Transform


class SinglePolicyDeployWrapper:
    """
    Wrapper class for a policy to be used in deployment.
    Should include sensor preprocessor and dataset postprocessor.
    """
    def __init__(
        self,
        cfg: SinglePolicyDeployConfig,
    ):
        self.cfg = cfg

        # model
        self.policy = make_policy(
            cfg.pretrained_policy,
            device=cfg.device,
            dataset_stats=None,
            robot_setup=None,
            use_compile=cfg.torch_compile,
        )
        self.policy.eval()
        print(f"[DeployPolicyWrapper] Policy Param: {sum(p.numel() for p in self.policy.parameters())}")
        print(f"[DeployPolicyWrapper] Policy VRAM usage: {torch.cuda.memory_allocated() / 1024 ** 3} GB")

        # Get the slice for action to execute.
        start_idx = cfg.pretrained_policy.n_obs_steps - 1
        end_idx = start_idx + cfg.n_action_steps
        self.output_action_slice = slice(start_idx, end_idx)  # Slice raw output action to exclude pass steps.

        # Determine the interpolation num.
        self.interpolation_num = math.ceil(
            self.cfg.control_fps / self.cfg.policy_fps
        ) * (self.cfg.n_action_steps - 1) + self.cfg.interpolation_redundancy

        # Callable pipeline.
        self.transform = cfg.data_transform

        if self.cfg.use_relative_action:
            # If using the relative action, maintain a dict recording the parent pose tf for each action.
            self.parent_pose_tf_mapping = dict(
                [(key, None) for key in self.cfg.action_relative_to_pose.keys()]
            )
            self.parent_pose_repr = "rotation_6d"  # TODO: get from config.
            self.parent_pose_kwargs = {}


        self.inference_delay_in_control_steps = math.ceil(
            self.cfg.control_fps * self.cfg.inference_delay
        ) 

        self.norm_images = cfg.norm_images

    def update_inference_delay(self, delay: float):
        # TODO: Exponential moving average for the inference delay.
        raise NotImplementedError("Not implemented yet.")

    def update_prompt(self, prompt: str):
        print(f"[DeployPolicyWrapper] Updating prompt to: {prompt}")
        self.cfg.prompt = prompt

    def _preprocess_obs(
        self, batch: Dict[str, torch.Tensor | np.ndarray]
    ) -> Dict[str, torch.Tensor]:
        """Data preprocessing of observation dictionary directly from the obs buffer.
        All the observations are flattened into a single tensor when coming from the obs buffer,
        so we need to unflatten the tensor back to the original shape.

        Args:
            obs_dict (Dict[str, torch.Tensor]): Observation dictionary.
        """
        for key, tensor in batch.items():
            this_shape = self.cfg.sensor_features[key].shape
            if self.cfg.sensor_features[key].dtype == FeatureType.VISUAL \
                    or self.cfg.sensor_features[key].dtype == FeatureType.IMAGE \
                    or self.cfg.sensor_features[key].dtype == FeatureType.VIDEO:
                # Handle image, video, convert to channel-first format (B, T, C, H, W)
                if this_shape[0] == 3 or this_shape[0] == 1:
                    # Reshape tensor to (h, w, c)
                    this_shape = (this_shape[1], this_shape[2], this_shape[0])
                if self.norm_images:
                    batch[key] = (
                        torch.tensor(tensor, dtype=torch.float32)
                        .reshape(1, self.cfg.n_obs_steps, *this_shape)
                        .permute(0, 1, 4, 2, 3) / 255.0  # To channel-first format.
                    )
                else:
                    batch[key] = (
                        torch.tensor(tensor, dtype=torch.uint8)
                        .reshape(1, self.cfg.n_obs_steps, *this_shape)
                        .permute(0, 1, 4, 2, 3)  # To channel-first format.
                    )
            else:
                # Handle low-dimensional state features.
                batch[key] = torch.tensor(tensor).reshape(
                    1, self.cfg.n_obs_steps, *this_shape
                )

        # Preprocess the sensor data.
        batch = self.transform.sensor_preprocessor(batch, eval_mode=True)
        if self.cfg.prompt is not None:
            batch[PROMPT_PREFIX] = [self.cfg.prompt]
        return batch

    @torch.no_grad()
    def predict_action(self, batch: Dict[str, torch.Tensor]):
        # Prepare the batch for the model.
        # Resize the flattened observation tensor and preprocess the sensor data.
        batch = self._preprocess_obs(batch)
        # Here, data format is the same as inside of dataset class except that the batch dimension is added.

        if self.cfg.use_relative_action:
            # Prepare the parent pose TF for each action that are relative.
            for action_key, parent_pose_key in self.cfg.action_relative_to_pose.items():
                self.parent_pose_tf_mapping[action_key] = Transform.from_rep(
                    batch[parent_pose_key][0, self.cfg.n_obs_steps - 1, ...],
                    from_rep=self.parent_pose_repr,
                    **self.parent_pose_kwargs,
                )

        batch = self.transform.dataset_postprocessor(batch, eval_mode=True)
        batch = self.transform.model_preprocessor(batch, eval_mode=True)
        batch = dict_apply(
            batch,
            lambda x: (
                x.to("cuda", non_blocking=True)
                if isinstance(x, torch.Tensor)
                else x
            ),
        )

        start_time = time.time()
        output = self.policy.predict_action(batch)

        # TODO: The design here is not decided yet.
        output = {
            "action": output.action.detach().cpu().numpy()[0, self.output_action_slice, ...],
        }
        end_time = time.time()
        print(f"Time taken to predict action: {end_time - start_time} seconds")

        # Output postprocessing.
        # Usually this split the action into multiple actions.
        # {"action_left": [1, T, D], "action_right": [1, T, D], ...}
        if self.cfg.use_relative_action:
            output = self.transform.output_processor(
                output,
                action_pose_mapping=self.parent_pose_tf_mapping,
                interpolation_num=self.interpolation_num,
                action_slice=(
                    self.inference_delay_in_control_steps,
                    self.interpolation_num,
                ),
            )
        else:
            output = self.transform.output_processor(
                output,
                interpolation_num=self.interpolation_num,
                action_slice=(
                    self.inference_delay_in_control_steps,
                    self.interpolation_num,
                ),
            )

        return output


class DeploySequentialSKillPolicyWrapper:
    """
    TODO: Support the sequential skill switching.
    """