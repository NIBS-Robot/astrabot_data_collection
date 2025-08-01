"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-28 18:41:07
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-28 18:42:14
FilePath: /code/projects/robot_policy_deploy/common/multi_policy_manager_jax.py
Description: Multi-policy manager for JAX-based Pi0 policies using Pi0DeployPolicyWrapper.
This module provides a manager for loading and switching between multiple Pi0 JAX policies,
leveraging the existing Pi0DeployPolicyWrapper for consistent observation processing.
"""

import os
import pathlib
import time
import threading
import numpy as np
from typing import Dict, Any, Optional

from robot_policy_deploy.common.deploy_policy_pi0 import Pi0DeployPolicyWrapper
from policy_learning.policy.pi0_jax.pi0_jax_config import Pi0JaxConfig
# from robot_common.robot_setups.robot_setup_configs import RobotSetupConfig


class JaxVlaPolicyManager:
    """
    Multi-policy manager for JAX-based Pi0 policies using Pi0DeployPolicyWrapper.

    This class manages multiple Pi0 JAX policies, providing capabilities to:
    - Load and unload policies dynamically using Pi0DeployPolicyWrapper
    - Switch between policies efficiently
    - Process observations with consistent preprocessing via the wrapper
    - Handle memory management for multiple policies
    """

    def __init__(
        self,
        ckpt_path,
        default_prompt,
        max_policies_in_memory=2,
        robot_setup_config=None,
    ):
        """
        Initialize the multi-policy manager.

        Args:
            ckpt_path: Path to checkpoint directory containing multiple policy checkpoints
            default_prompt: Default prompt for policies
            max_policies_in_memory: Maximum number of policies to keep in memory
            robot_setup_config: Robot setup configuration for data processing
        """
        self.ckpt_path = ckpt_path
        self.default_prompt = default_prompt
        self.max_policies_in_memory = max_policies_in_memory
        self.robot_setup_config = robot_setup_config

        # Get all checkpoint directories
        self.checkpoint_dirs = [
            d
            for d in os.listdir(ckpt_path)
            if os.path.isdir(os.path.join(ckpt_path, d))
        ]
        self.total_policies = len(self.checkpoint_dirs)

        # Policies in memory - store Pi0DeployPolicyWrapper instances
        self.loaded_policies = {}  # {index: Pi0DeployPolicyWrapper}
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
        """Load a single policy using Pi0DeployPolicyWrapper"""
        if policy_index in self.loaded_policies:
            return self.loaded_policies[policy_index]

        print(f"🔄 Loading policy {policy_index}...")
        start_time = time.time()

        checkpoint_dir = (
            pathlib.Path(self.ckpt_path) / self.checkpoint_dirs[policy_index]
        )

        # Create Pi0DeployPolicyWrapper instance
        policy_wrapper = Pi0DeployPolicyWrapper(
            cfg=Pi0JaxConfig(),
            checkpoint_dir=checkpoint_dir,
            robot_setup_config=self.robot_setup_config,
            default_prompt=self.default_prompt,
        )

        load_time = time.time() - start_time
        print(f"✅ Loaded policy {policy_index} in {load_time:.2f}s")

        return policy_wrapper

    def _promote_policy_to_active(self, policy_index):
        """Activate policy (warm up JAX compilation) using the wrapper's predict_action"""
        if policy_index in self.warmed_policies:
            return

        print(f"🔥 Warming up policy {policy_index}...")
        start_time = time.time()

        policy_wrapper = self.loaded_policies[policy_index]

        # Create test data for warmup with realistic observation structure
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

        # Warmup using the wrapper's predict_action method
        _ = policy_wrapper.predict_action(test_obs_dict, "test prompt")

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
            policy_wrapper = self._load_single_policy(policy_index)

            with self.policy_lock:
                self.loaded_policies[policy_index] = policy_wrapper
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
                policy_wrapper = self._load_single_policy(policy_index)

                with self.policy_lock:
                    self.loaded_policies[policy_index] = policy_wrapper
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
        """Get current policy wrapper"""
        if self.current_policy_index in self.loaded_policies:
            return self.loaded_policies[self.current_policy_index]
        return None

    def predict_action(self, obs_dict: Dict[str, Any], prompt: Optional[str] = None):
        """
        Predict action using the current policy wrapper.

        Args:
            obs_dict: Observation dictionary
            prompt: Optional prompt for the policy

        Returns:
            Predicted action in Euler angle format or None if failed
        """
        policy_wrapper = self.get_current_policy()
        if policy_wrapper is None:
            print("❌ No policy currently loaded")
            return None

        return policy_wrapper.predict_action(obs_dict, prompt)

    def update_prompt(self, prompt: str):
        """
        Update the default prompt for all policies.

        Args:
            prompt: New default prompt
        """
        self.default_prompt = prompt
        print(f"✅ Updated default prompt to: {prompt}")

        # Update prompt for currently loaded policies
        for policy_wrapper in self.loaded_policies.values():
            policy_wrapper.default_prompt = prompt
