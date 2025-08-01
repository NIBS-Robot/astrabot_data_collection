"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-28 18:41:07
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-28 18:42:14
FilePath: /code/projects/robot_policy_deploy/common/multi_policy_manager_jax.py
Description:
"""

import os
import pathlib
import time
import threading
import numpy as np
import jax.numpy as jnp
from typing import Dict, Any, Optional

import policy_learning.policy.pi0_jax.models.model as _model
import policy_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
from policy_learning.policy.pi0_jax.training import checkpoints as _checkpoints
from policy_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
from policy_learning.policy.pi0_jax import transforms
from policy_learning.policy.pi0_jax.models import tokenizer
from robot_common.robot_setups.xarm.xarm_setup_configs import XarmDualPI0JaxSetupConfig
from robot_common.utils.transform_util import Transform


def process_observation(
    policy, norm_stats, obs_dict: Dict[str, Any], prompt: Optional[str]
) -> Optional[np.ndarray]:
    """
    Process the observation through the policy.

    Args:
        obs_dict: The observation data dictionary

    Returns:
        The predicted action or None if processing failed
    """
    if not obs_dict or not policy:
        return None

    try:
        # Make sure the images are properly reshaped and processed before passing to the model
        if "observation_images_head" in obs_dict:
            head_img = np.array(obs_dict["observation_images_head"]).reshape(
                480, 640, 3
            )
        else:
            head_img = np.array(obs_dict["observation_images_right_eye"]).reshape(
                480, 640, 3
            )
        left_wrist_img = np.array(obs_dict["observation_images_left_wrist"]).reshape(
            480, 640, 3
        )
        right_wrist_img = np.array(obs_dict["observation_images_right_wrist"]).reshape(
            480, 640, 3
        )
        if np.array(obs_dict["observation_states_ee_pose_left"]).shape == (6,):
            ee_pose_left = Transform.convert(
                obs_dict["observation_states_ee_pose_left"],
                from_rep="euler",
                to_rep="rotation_6d",
                seq="ZYX",
                degrees=False,
                euler_in_rpy=True,
            )
            ee_pose_right = Transform.convert(
                obs_dict["observation_states_ee_pose_right"],
                from_rep="euler",
                to_rep="rotation_6d",
                seq="ZYX",
                degrees=False,
                euler_in_rpy=True,
            )
        else:
            ee_pose_left = obs_dict["observation_states_ee_pose_left"]
            ee_pose_right = obs_dict["observation_states_ee_pose_right"]
        # Format observation with the resized images
        observation = {
            "image": {
                "base_0_rgb": head_img,
                "left_wrist_0_rgb": left_wrist_img,
                "right_wrist_0_rgb": right_wrist_img,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
            "observation_states_ee_pose_left": ee_pose_left,
            "observation_states_joint_angle_left": np.array(
                obs_dict["observation_states_joint_angle_left"]
            ),
            "observation_states_gripper_position_left": np.array(
                obs_dict["observation_states_gripper_position_left"]
            ),
            "observation_states_ee_pose_right": ee_pose_right,
            "observation_states_joint_angle_right": np.array(
                obs_dict["observation_states_joint_angle_right"]
            ),
            "observation_states_gripper_position_right": np.array(
                obs_dict["observation_states_gripper_position_right"]
            ),
        }

        if prompt:
            observation["prompt"] = prompt

        # Run policy inference
        result, _ = policy.infer(observation)
        action_pred = result["actions"]

        # Prepare state vector as expected by the model
        state_components = [
            observation["observation_states_ee_pose_left"],
            observation["observation_states_gripper_position_left"],
            observation["observation_states_ee_pose_right"],
            observation["observation_states_gripper_position_right"],
        ]
        state = np.concatenate(state_components, axis=-1)

        return action_pred, state

    except Exception as e:
        print(f"Error processing observation: {e}")
        import traceback

        print(traceback.format_exc())
        return None


class JaxVlaPolicyManager:
    def __init__(self, ckpt_path, default_prompt, max_policies_in_memory=2):
        self.ckpt_path = ckpt_path
        self.default_prompt = default_prompt
        self.max_policies_in_memory = max_policies_in_memory

        # Get all checkpoint directories
        self.checkpoint_dirs = [
            d
            for d in os.listdir(ckpt_path)
            if os.path.isdir(os.path.join(ckpt_path, d))
        ]
        self.total_policies = len(self.checkpoint_dirs)

        # Policies in memory
        self.loaded_policies = {}  # {index: (policy, norm_stats)}
        self.warmed_policies = set()  # Indices of warmed up policies
        self.current_policy_index = 0

        # Thread safety
        self.policy_lock = threading.Lock()
        self.loading_event = threading.Event()
        self.loading_event.set()

        print(
            f"Found {self.total_policies} policies, max {max_policies_in_memory} in memory"
        )

    def _load_single_policy(self, policy_index):
        """Load a single policy"""
        if policy_index in self.loaded_policies:
            return self.loaded_policies[policy_index]

        print(f"🔄 Loading policy {policy_index}...")
        start_time = time.time()

        checkpoint_dir = (
            pathlib.Path(self.ckpt_path) / self.checkpoint_dirs[policy_index]
        )

        # Initialize policy
        policy = Pi0JaxPolicy(model=None, config=_pi0_jax_config.Pi0JaxConfig())
        model_instance = policy.load(
            _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
        )
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", "assets")

        task_cfg = XarmDualPI0JaxSetupConfig()

        policy = Pi0JaxPolicy(
            model_instance,
            transforms=[
                transforms.Normalize(norm_stats, use_quantiles=False),
                transforms.InjectDefaultPrompt(self.default_prompt),
                transforms.ResizeImages(224, 224),
                transforms.TokenizePrompt(tokenizer.PaligemmaTokenizer(48)),
            ],
            output_transforms=[
                transforms.Unnormalize(norm_stats, use_quantiles=False),
            ],
            config=_pi0_jax_config.Pi0JaxConfig(),
            task=task_cfg,
        )

        load_time = time.time() - start_time
        print(f"✅ Loaded policy {policy_index} in {load_time:.2f}s")

        return policy, norm_stats

    def _promote_policy_to_active(self, policy_index):
        """Activate policy (warm up JAX compilation)"""
        if policy_index in self.warmed_policies:
            return

        print(f"🔥 Warming up policy {policy_index}...")
        start_time = time.time()

        policy, norm_stats = self.loaded_policies[policy_index]

        # Create test data for warmup
        test_obs_dict = {
            "observation_images_head": np.random.randint(
                0, 255, (480, 640, 3), dtype=np.uint8
            ),
            "observation_images_left_wrist": np.random.randint(
                0, 255, (480, 640, 3), dtype=np.uint8
            ),
            "observation_images_right_wrist": np.random.randint(
                0, 255, (480, 640, 3), dtype=np.uint8
            ),
            "observation_states_ee_pose_left": np.random.randn(6),
            "observation_states_joint_angle_left": np.random.randn(7),
            "observation_states_gripper_position_left": np.array([0.5]),
            "observation_states_ee_pose_right": np.random.randn(6),
            "observation_states_joint_angle_right": np.random.randn(7),
            "observation_states_gripper_position_right": np.array([0.5]),
        }

        # Warmup
        _ = process_observation(policy, norm_stats, test_obs_dict, "test prompt")

        warmup_time = time.time() - start_time
        print(f"✅ Warmed up policy {policy_index} in {warmup_time:.2f}s")

        self.warmed_policies.add(policy_index)

    def _release_policy(self, policy_index, kill_policy=True):
        """Release policy memory"""
        if policy_index not in self.loaded_policies:
            return

        start_time = time.time()

        with self.policy_lock:
            if kill_policy:
                # Completely delete policy
                del self.loaded_policies[policy_index]
                self.warmed_policies.discard(policy_index)
                print(f"🗑️  Killed policy {policy_index}")
            else:
                # Keep policy but mark as unwarmed (need re-warmup next time)
                self.warmed_policies.discard(policy_index)
                print(f"💾 Kept policy {policy_index} in memory but unwarmed")

        # Clear JAX cache (optional)
        # jax.clear_caches()  # Use carefully, may affect other policies

        release_time = time.time() - start_time
        print(f"✅ Released policy {policy_index} in {release_time:.2f}s")

    def _manage_memory(self):
        """Manage memory, ensure not exceeding max policy count"""
        if len(self.loaded_policies) <= self.max_policies_in_memory:
            return

        # Find least recently used policy (except current policy)
        candidates = [
            idx
            for idx in self.loaded_policies.keys()
            if idx != self.current_policy_index
        ]

        if candidates:
            oldest_policy = candidates[0]  # Simplified: delete the first one
            self._release_policy(oldest_policy, kill_policy=True)

    def sync_load_policy(self, policy_index):
        """Synchronously load policy (for initial loading)"""
        if policy_index >= self.total_policies:
            print(f"⚠️ Policy index {policy_index} out of range")
            return False

        if policy_index in self.loaded_policies:
            print(f"✅ Policy {policy_index} already loaded")
            return True

        print(f"🔄 Synchronously loading policy {policy_index}...")
        start_time = time.time()

        try:
            policy, norm_stats = self._load_single_policy(policy_index)

            with self.policy_lock:
                self.loaded_policies[policy_index] = (policy, norm_stats)
                self._manage_memory()

            # Warm up the policy immediately
            self._promote_policy_to_active(policy_index)

            self.current_policy_index = policy_index
            load_time = time.time() - start_time
            print(
                f"✅ Synchronously loaded and warmed up policy {policy_index} in {load_time:.2f}s"
            )

            # Preload next policy asynchronously
            next_index = (policy_index + 1) % self.total_policies
            if next_index not in self.loaded_policies:
                self.async_load_policy(next_index)

            return True

        except Exception as e:
            print(f"❌ Failed to sync load policy {policy_index}: {e}")
            return False

    def async_load_policy(self, policy_index):
        """Asynchronously load policy"""
        if policy_index in self.loaded_policies:
            return

        def load_fn():
            try:
                self.loading_event.clear()
                policy, norm_stats = self._load_single_policy(policy_index)

                with self.policy_lock:
                    self.loaded_policies[policy_index] = (policy, norm_stats)
                    self._manage_memory()

                self.loading_event.set()
                print(f"✅ Async loaded policy {policy_index}")

            except Exception as e:
                print(f"❌ Failed to async load policy {policy_index}: {e}")
                self.loading_event.set()

        thread = threading.Thread(target=load_fn, daemon=True)
        thread.start()

    def switch_to_policy(self, policy_index):
        """Switch to specified policy"""
        if policy_index >= self.total_policies:
            print(f"⚠️ Policy index {policy_index} out of range")
            return False

        # If policy not loaded, load it first
        if policy_index not in self.loaded_policies:
            print(f"⏳ Policy {policy_index} not loaded, loading now...")
            self.async_load_policy(policy_index)

            # Wait for loading to complete
            self.loading_event.wait(timeout=30)  # 30 second timeout

            if policy_index not in self.loaded_policies:
                print(f"❌ Failed to load policy {policy_index}")
                return False

        # Warm up policy (if not warmed up)
        if policy_index not in self.warmed_policies:
            self._promote_policy_to_active(policy_index)

        self.current_policy_index = policy_index
        print(f"✅ Switched to policy {policy_index}")

        # Preload next policy
        next_index = (policy_index + 1) % self.total_policies
        if next_index not in self.loaded_policies:
            self.async_load_policy(next_index)

        return True

    def get_current_policy(self):
        """Get current policy"""
        if self.current_policy_index in self.loaded_policies:
            return self.loaded_policies[self.current_policy_index]
        return None, None
