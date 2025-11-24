"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-30 18:43:54
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-24 16:51:41
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/data_postprocessor.py
Description: Data postprocessor for UMI dataset

"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from loguru import logger

from robot_common.constants import (
    ACTION_PREFIX,
    OBS_STATE_GRIPPER,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
)
from robot_common.utils.transform_util import Transform, Rotation
from robot_data_collection.umi.dataset.configs.data_postprocessor_cfg import (
    DataPostProcessorCfg,
)


class DataPostProcessor:
    """Data postprocessor for UMI dataset"""

    def __init__(self, cfg: DataPostProcessorCfg):
        self.cfg = cfg
        self.info_path = Path()
        self.info_json = {}
        self.parquet_files = []
        self.detected_suffixes = []
        self.if_data_was_processed = False

    def process(self, data_path: str):
        """Process the data

        Processing Pipeline:
        1. action_offset: Applies spatial offset to action poses (gripper unchanged)
        2. abs/rel_processing: Creates state columns with actual gripper widths [width_min, width_max]
                               Action columns remain with original gripper values
        3. gripper_norm: Normalizes both action and state gripper values to [0, 1]
        4. ik_reachability: Check IK solvability after action shift

        Expected Data Ranges:
        - Input action gripper: Should match gripper_action_range in gripper_norm config
        - Output action gripper: [0, 1] (after gripper_norm) or original range (if gripper_norm disabled)
        - Output state gripper: [0, 1] (after gripper_norm) or [width_min, width_max] (if gripper_norm disabled)
        """
        self._load_dataset(data_path)

        # Apply action offset if enabled
        if self.cfg.action_offset.enabled:
            for suffix in self.detected_suffixes:
                offset = (
                    self.cfg.action_offset.left_offset
                    if suffix == LEFT_SUFFIX
                    else self.cfg.action_offset.right_offset
                )
                self._apply_offset(suffix, offset)

        # Apply action relative processing if enabled
        if self.cfg.action_relative_processing.enabled:
            for suffix in self.detected_suffixes:
                self._process_rel_action(suffix, self.cfg.action_relative_processing)

        # Apply action absolute processing if enabled
        if self.cfg.action_absolute_processing.enabled:
            for suffix in self.detected_suffixes:
                self._process_abs_action(suffix, self.cfg.action_absolute_processing)

        # Apply gripper normalization if enabled
        if self.cfg.gripper_normalization.enabled:
            self._process_gripper_norm(self.cfg.gripper_normalization)

        # Apply IK reachability if enabled
        if self.cfg.ik_reachability.enabled:
            self._process_ik_reachability(self.cfg.ik_reachability)

        self._update_info_json()

    def _load_dataset(self, data_path: str):
        """Load data from the specified path and validate processing status"""
        self.data_path = Path(data_path)
        self.info_path = self.data_path / "meta" / "info.json"
        self.parquet_files = sorted(list(self.data_path.rglob("*.parquet")))
        self._validate_dataset()
        self._get_action_suffixes()
        logger.info("Data loaded successfully.")
        logger.info(f"Found {len(self.parquet_files)} parquet files")
        return self.parquet_files

    def _validate_dataset(self):
        """Validate the dataset and check processing status"""
        if not Path(self.data_path).exists():
            raise AssertionError(f"Data path {self.data_path} does not exist")
        if not self.parquet_files:
            raise AssertionError(f"No parquet files found at {self.data_path}")
        if not self.info_path.exists():
            raise AssertionError(f"No info.json found at {self.info_path}")

        with open(self.info_path, "r") as f:
            self.info_json = json.load(f)
            if (
                self.info_json.get("post_process", False)
                and not self.cfg.force_reprocess
            ):
                raise AssertionError(
                    f"Data was already processed. Use force_reprocess=True to override."
                )

        # Ensure features key exists for adding new features
        if "features" not in self.info_json:
            self.info_json["features"] = {}

    def _get_action_suffixes(self):
        """Detect which action suffixes exist in the data"""
        sample_df = pd.read_parquet(self.parquet_files[0])

        for suffix in [LEFT_SUFFIX, RIGHT_SUFFIX]:
            if f"{ACTION_PREFIX}_{suffix}" in sample_df.columns:
                self.detected_suffixes.append(suffix)

        if not self.detected_suffixes:
            raise AssertionError("No action suffixes found in data")

        logger.info(
            f"Detected action suffixes: {[f'{ACTION_PREFIX}_{s}' for s in self.detected_suffixes]}"
        )

    def _update_info_json(self):
        """Update the info.json"""
        self.info_json["post_process"] = True
        with open(self.info_path, "w") as f:
            json.dump(self.info_json, f, indent=4)
        logger.info("Updated info.json")

    def _load_episodes_jsonl(self) -> tuple[list[dict], dict[int, dict]]:
        """Load episodes.jsonl and create episode mapping

        Returns:
            episodes: List of all episode entries
            episode_to_meta: Mapping from episode_index to episode metadata
        """
        episodes_jsonl_path = self.data_path / "meta" / "episodes.jsonl"

        if not episodes_jsonl_path.exists():
            logger.warning(f"episodes.jsonl not found at {episodes_jsonl_path}")
            return [], {}

        episodes = []
        with open(episodes_jsonl_path, "r") as f:
            for line in f:
                episodes.append(json.loads(line))

        episode_to_meta = {}
        for episode in episodes:
            episode_idx = episode.get("episode_index")
            if episode_idx is not None:
                episode_to_meta[episode_idx] = episode

        return episodes, episode_to_meta

    def _save_episodes_jsonl(self, episodes: list[dict]):
        """Save episodes to episodes.jsonl"""
        episodes_jsonl_path = self.data_path / "meta" / "episodes.jsonl"
        with open(episodes_jsonl_path, "w") as f:
            for episode in episodes:
                f.write(json.dumps(episode) + "\n")

    def _extract_episode_index(self, parquet_file: Path) -> int:
        """Extract episode index from parquet filename

        Args:
            parquet_file: Path to parquet file (format: episode_XXXXX.parquet)

        Returns:
            episode_index: Integer episode index
        """
        return int(parquet_file.stem.split("_")[-1])

    def _extract_pose_list(self, df: pd.DataFrame, action_col: str) -> list[np.ndarray]:
        """Extract pose list from action column

        Args:
            df: DataFrame with action data
            action_col: Name of action column

        Returns:
            pose_list: List of [x, y, z, rotation_6d] (9-dim) arrays
        """
        pose_list = []
        for action in df[action_col]:
            if isinstance(action, (list, tuple, np.ndarray)):
                arr = np.array(action)
                # Remove gripper to get pose in rotation_6d format
                pose_list.append(arr[:-1])
        return pose_list

    def _add_feature_to_info(
        self,
        feature_name: str,
        dtype: str = "float32",
        shape: list = [1],
        names=None,
        rep: str = None,
    ):
        """Add feature information to info.json"""
        feature_info = {"dtype": dtype, "shape": shape, "names": names}
        if rep is not None:
            feature_info["rep"] = rep
        self.info_json["features"][feature_name] = feature_info
        logger.info(f"Added feature '{feature_name}' to info.json (rep={rep})")

    def _apply_offset(self, suffix: str, offset: tuple[float, float, float]):
        """Apply spatial offset transformation to action

        Applies a translation offset to the action pose while preserving rotation and gripper.
        The offset is applied as: new_pose = original_pose * offset_transform

        Args:
            suffix: Action suffix (left/right)
            offset: (x, y, z) translation offset in meters
        """
        action_col = f"{ACTION_PREFIX}_{suffix}"

        # Skip if offset is zero
        if all(abs(o) < 1e-6 for o in offset):
            logger.info(f"Skipping offset for {action_col} (offset is zero)")
            return

        tf_offset = Transform(
            rotation=Rotation.identity(), translation=np.array(offset)
        )

        for parquet_file in tqdm(
            self.parquet_files, desc=f"Applying offset to {action_col}"
        ):
            df = pd.read_parquet(parquet_file)
            if action_col not in df.columns or len(df) == 0:
                continue

            def apply_offset(action):
                if isinstance(action, (list, tuple, np.ndarray)):
                    arr = np.array(action)
                    tf = Transform.from_rep(arr[:-1], from_rep="rotation_6d")
                    new_tf = tf * tf_offset
                    new_arr = np.concatenate(
                        [new_tf.to_rep(to_rep="rotation_6d"), [arr[-1]]]
                    )
                    return new_arr.tolist()
                return action

            df[action_col] = df[action_col].apply(apply_offset)
            df.to_parquet(parquet_file, index=False)

        logger.info(
            f"Offset transformation completed for {action_col} with offset {offset}"
        )

    def _process_abs_action(self, suffix: str, cfg):
        """Process absolute action

        Saves current action as state and shifts action forward by forward_frames.
        Optionally separates gripper width from state.
        """
        action_col = f"{ACTION_PREFIX}_{suffix}"
        abs_state_col = cfg.abs_state_key.format(suffix=suffix)
        gripper_col = cfg.abs_gripper_width_key.format(suffix=suffix)

        for parquet_file in tqdm(
            self.parquet_files, desc=f"Processing absolute {action_col}"
        ):
            df = pd.read_parquet(parquet_file)
            if action_col not in df.columns or len(df) == 0:
                continue

            n = len(df)

            # Save current action, potentially splitting state and gripper
            if cfg.separate_gripper:
                df[abs_state_col] = df[action_col].apply(
                    lambda x: np.array(x)[:9].tolist()
                )
                df[gripper_col] = df[action_col].apply(
                    lambda x: cfg.gripper.get_gripper_width(
                        float(np.array(x)[cfg.width_idx])
                    )
                )
            else:
                df[abs_state_col] = df[action_col].copy()

            # Shift action forward
            if cfg.forward_frames > 0:
                shifted = df[action_col].shift(-cfg.forward_frames)
                if n > cfg.forward_frames:
                    shifted.iloc[-cfg.forward_frames :] = df[action_col].iloc[-1]
                else:
                    shifted.fillna(df[action_col].iloc[-1], inplace=True)
                df[action_col] = shifted

            df.to_parquet(parquet_file, index=False)

        # Add features to info
        if cfg.separate_gripper:
            self._add_feature_to_info(abs_state_col, shape=[9], rep="rotation_6d")
            self._add_feature_to_info(gripper_col, shape=[1], rep=None)
        else:
            self._add_feature_to_info(abs_state_col, shape=[10], rep="rotation_6d")

        logger.info(f"Absolute action processing completed for {suffix}")

    def _process_rel_action(self, suffix: str, cfg):
        """Process relative action

        Creates three outputs:
        1. Absolute state (with gripper width from gripper.get_gripper_width())
        2. Relative state (transform w.r.t. first frame)
        3. Modified action (shifted forward with continuous gripper)
        """
        action_col = f"{ACTION_PREFIX}_{suffix}"
        abs_state_col = cfg.abs_state_key.format(suffix=suffix)
        rel_state_col = cfg.rel_state_key.format(suffix=suffix)
        gripper_col = cfg.abs_gripper_width_key.format(suffix=suffix)

        for parquet_file in tqdm(
            self.parquet_files, desc=f"Processing relative {action_col}"
        ):
            df = pd.read_parquet(parquet_file)
            if action_col not in df.columns or len(df) == 0:
                continue

            n = len(df)
            actions = df[action_col].apply(lambda x: np.array(x))
            first_9 = actions.apply(lambda x: x[:9])
            gripper_actions = actions.apply(lambda x: float(x[cfg.width_idx]))

            # Process 1: Save state and convert gripper action to width
            # Use gripper.get_gripper_width() to convert action to actual width
            gripper_widths = gripper_actions.apply(cfg.gripper.get_gripper_width)

            if cfg.separate_gripper:
                df[abs_state_col] = first_9.apply(lambda x: x.tolist())
                df[gripper_col] = gripper_widths.tolist()
            else:
                df[abs_state_col] = [
                    np.concatenate([f9, [gw]]).tolist()
                    for f9, gw in zip(first_9, gripper_widths)
                ]

            # Process 2: Calculate relative transform w.r.t. first frame
            if n > 0:
                first_tf = Transform.from_rep(first_9.iloc[0], from_rep="rotation_6d")
                rel_transforms = first_9.apply(
                    lambda x: (
                        Transform.from_rep(x, from_rep="rotation_6d")
                        * first_tf.inverse()
                    )
                    .to_rep(to_rep="rotation_6d")
                    .tolist()
                )
                df[rel_state_col] = rel_transforms
            else:
                df[rel_state_col] = [[0.0] * 9] * n

            # Process 3: Shift action forward (keep continuous gripper values)
            shifted_first_9 = first_9.shift(-cfg.forward_frames)
            shifted_gripper = gripper_actions.shift(-cfg.forward_frames)

            if n > cfg.forward_frames:
                shifted_first_9.iloc[-cfg.forward_frames :] = first_9.iloc[-1]
                shifted_gripper.iloc[-cfg.forward_frames :] = gripper_actions.iloc[-1]
            else:
                shifted_first_9.fillna(first_9.iloc[-1], inplace=True)
                shifted_gripper.fillna(gripper_actions.iloc[-1], inplace=True)

            df[action_col] = [
                np.concatenate([f9, [ga]]).tolist()
                for f9, ga in zip(shifted_first_9, shifted_gripper)
            ]

            df.to_parquet(parquet_file, index=False)

        # Add features to info
        if cfg.separate_gripper:
            self._add_feature_to_info(abs_state_col, shape=[9], rep="rotation_6d")
            self._add_feature_to_info(gripper_col, shape=[1], rep=None)
        else:
            self._add_feature_to_info(abs_state_col, shape=[10], rep="rotation_6d")
        self._add_feature_to_info(rel_state_col, shape=[9], rep="rotation_6d")

        logger.info(f"Relative action processing completed for {suffix}")

    def _process_gripper_norm(self, cfg):
        """Process gripper normalization

        Normalizes gripper values in action and state columns:
        - Actions: Normalize from gripper_action_range to [0, 1] or binary
        - States: Normalize from gripper_state_range to [0, 1] or binary

        Important:
        - Action gripper should be in [gripper_action_min, gripper_action_max] before this step
        - State gripper should be in [gripper_width_min, gripper_width_max] after abs/rel processing
        - This step ensures final output is in [0, 1] range for both
        """
        state_min, state_max = cfg.gripper_state_range
        action_min, action_max = cfg.gripper_action_range

        logger.info(
            f"Normalizing action gripper from [{action_min}, {action_max}] to [0, 1]"
        )
        logger.info(
            f"Normalizing state gripper from [{state_min}, {state_max}] to [0, 1]"
        )

        for parquet_file in tqdm(
            self.parquet_files, desc="Processing gripper normalization"
        ):
            df = pd.read_parquet(parquet_file)
            action_cols = [col for col in df.columns if col.startswith(ACTION_PREFIX)]
            # Only process state columns that explicitly contain gripper (not the pose-only columns)
            state_cols = [
                col for col in df.columns if col.startswith(OBS_STATE_GRIPPER)
            ]

            if not action_cols and not state_cols:
                continue

            # Process action columns (gripper is last element in array)
            for col in action_cols:

                def process_action(x):
                    if isinstance(x, (list, tuple, np.ndarray)):
                        arr = np.array(x)
                        width = float(arr[-1])
                        if cfg.if_binary_action:
                            arr[-1] = (
                                1.0 if width < cfg.gripper_action_threshold else 0.0
                            )
                        else:
                            arr[-1] = np.clip(
                                (width - action_min) / (action_max - action_min), 0, 1
                            )
                        return arr.tolist()
                    return x

                df[col] = df[col].apply(process_action)

            # Process state columns (scalar or last element)
            for col in state_cols:

                def process_state(x):
                    # Handle both scalar and array formats
                    if isinstance(x, (int, float)):
                        width = float(x)
                        if cfg.if_binary_state:
                            return 1.0 if width > (state_min + state_max) / 2 else 0.0
                        else:
                            return float(
                                np.clip(
                                    (width - state_min) / (state_max - state_min), 0, 1
                                )
                            )
                    elif isinstance(x, (list, tuple, np.ndarray)):
                        arr = np.array(x)
                        if arr.size == 1:
                            width = float(arr[0])
                        else:
                            width = float(arr[-1])

                        if cfg.if_binary_state:
                            normalized = (
                                1.0 if width > (state_min + state_max) / 2 else 0.0
                            )
                        else:
                            normalized = float(
                                np.clip(
                                    (width - state_min) / (state_max - state_min), 0, 1
                                )
                            )

                        if arr.size == 1:
                            return normalized
                        else:
                            result = arr.copy()
                            result[-1] = normalized
                            return result.tolist()
                    return x

                df[col] = df[col].apply(process_state)

            df.to_parquet(parquet_file, index=False)

        logger.info("Gripper normalization completed")

    def _process_ik_reachability(self, cfg):
        """Process IK reachability

        Checks if all action poses in each episode can be solved by IK.
        If any pose fails, marks the episode as "fail" in episodes.jsonl.
        """
        # Load episodes
        episodes, episode_to_meta = self._load_episodes_jsonl()
        if not episodes:
            logger.warning("Skipping IK reachability check (no episodes.jsonl found)")
            return

        failed_episodes = []
        missing_episodes = []

        # Check each parquet file
        for parquet_file in tqdm(self.parquet_files, desc="Checking IK reachability"):
            episode_idx = self._extract_episode_index(parquet_file)

            if episode_idx not in episode_to_meta:
                missing_episodes.append(episode_idx)
                continue

            df = pd.read_parquet(parquet_file)
            if len(df) == 0:
                continue

            # Check IK for each arm
            if self._check_episode_ik(df, episode_idx, cfg):
                failed_episodes.append(episode_idx)
                self._mark_episode_failed(episode_to_meta[episode_idx], episode_idx)

        # Log summary
        if missing_episodes:
            logger.warning(
                f"{len(missing_episodes)}/{len(self.parquet_files)} episodes not found in episodes.jsonl "
                f"(first few: {missing_episodes[:5]})"
            )

        # Save updated episodes
        if failed_episodes:
            self._save_episodes_jsonl(episodes)
            logger.info(
                f"IK reachability check completed. Failed episodes: {len(failed_episodes)}/{len(self.parquet_files)}"
            )
            logger.info(f"Failed episode indices: {failed_episodes}")
        else:
            logger.info("IK reachability check completed. All episodes passed.")

    def _check_episode_ik(self, df: pd.DataFrame, episode_idx: int, cfg) -> bool:
        """Check if episode passes IK reachability

        Returns:
            True if episode failed IK check, False if passed
        """
        for suffix in self.detected_suffixes:
            action_col = f"{ACTION_PREFIX}_{suffix}"

            if action_col not in df.columns:
                continue

            # Get IK solver for this arm
            ik_solver = (
                cfg.left_ik_solver if suffix == LEFT_SUFFIX else cfg.right_ik_solver
            )

            # Extract poses
            pose_list = self._extract_pose_list(df, action_col)
            if not pose_list:
                continue

            # Run batch IK
            try:
                _, converged_list = ik_solver.batch_ik(pose_list, cfg.solver_cfg)

                # Check if all poses converged
                if not all(converged_list):
                    num_failed = sum(1 for c in converged_list if not c)
                    logger.warning(
                        f"Episode {episode_idx} {suffix}: {num_failed}/{len(converged_list)} "
                        f"poses failed IK"
                    )
                    return True
            except Exception as e:
                logger.error(f"Episode {episode_idx} {suffix}: IK solver error: {e}")
                return True

        return False

    def _mark_episode_failed(self, episode_meta: dict, episode_idx: int):
        """Mark episode as failed in episode metadata"""
        # Update top-level quality field
        if "quality" in episode_meta:
            episode_meta["quality"] = "fail"

        # Update frame_labels.skill.skill_quality
        if "frame_labels" in episode_meta and "skill" in episode_meta["frame_labels"]:
            skill_quality = episode_meta["frame_labels"]["skill"].get(
                "skill_quality", []
            )
            if skill_quality:
                episode_meta["frame_labels"]["skill"]["skill_quality"] = [
                    "fail" for _ in skill_quality
                ]
                logger.info(
                    f"Marked episode {episode_idx} as 'fail' due to IK reachability"
                )
