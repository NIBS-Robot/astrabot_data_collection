"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-06 16:54:55
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-22 14:43:02
FilePath: /rndcode/projects/robot_data_collection/umi/utils/data_processor.py
Description: Data processor with dataclass-based configuration for optional post-processing
"""

import json
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from dataclasses import dataclass, field

from robot_common.constants import (
    ACTION_PREFIX,
    RIGHT_SUFFIX,
    OBS_STATE_PREFIX,
    OBS_STATE_GRIPPER,
)
from robot_common.utils.transform_util import Transform, Rotation

from robot_data_collection.umi.hardware.gripper import (
    UmiGripper,
    BaseGripper,
)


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

    # Additional processing can be added here as new dataclass fields

    def __post_init__(self):
        if (
            self.action_right_absolute_processing.enabled
            and self.action_right_relative_processing.enabled
        ):
            raise AssertionError(
                "action_right_absolute_processing and action_right_relative_processing cannot be enabled at the same time"
            )


class DataProcessor:
    """Refactored data processor with dataclass-based configuration for optional post-processing"""

    def __init__(self, cfg: DataProcessorCfg):
        self.cfg = cfg
        self.if_data_was_processed = False
        self.parquet_files = []
        self.info_file = None

    def load_data(self, data_path: str):
        """Load data from the specified path and validate processing status"""
        data_path = Path(data_path)
        self.info_file = data_path / "meta" / "info.json"
        self._validate_if_data_was_processed()
        self.parquet_files = sorted(list(data_path.rglob("*.parquet")))
        logging.info(f"Found {len(self.parquet_files)} parquet files")
        logging.info(f"File names: {[f.name for f in self.parquet_files]}")
        return self.parquet_files

    def _validate_if_data_was_processed(self):
        """Validate if data was already processed"""
        if not self.info_file.exists():
            raise AssertionError(f"No info.json found")
        with open(self.info_file, "r") as f:
            info = json.load(f)

        if info.get("post_process", False) and not self.cfg.force_reprocess:
            self.if_data_was_processed = True
            raise AssertionError(
                f"Data was already processed. Use force_reprocess=True to override."
            )
        else:
            self.if_data_was_processed = False

    def process(self, data_path: str):
        """Main processing method that applies all enabled post-processing steps"""
        self.load_data(data_path)

        # Apply absolute action_right transformation if enabled
        if self.cfg.action_right_offset.enabled:
            self.apply_offset_to_all_action_right()

        # Apply action_right processing if enabled
        if self.cfg.action_right_relative_processing.enabled:
            self.process_rel_action_right(
                width_idx=self.cfg.action_right_relative_processing.width_idx,
                out_column1=self.cfg.action_right_relative_processing.out_column1,
                out_column2=self.cfg.action_right_relative_processing.out_column2,
                forward_frames=self.cfg.action_right_relative_processing.forward_frames,
                separate_gripper=self.cfg.action_right_relative_processing.separate_gripper,
                gripper_column1=self.cfg.action_right_relative_processing.gripper_column1,
            )

        # Apply action_right absolute processing if enabled
        if self.cfg.action_right_absolute_processing.enabled:
            self.process_abs_action_right(
                width_idx=self.cfg.action_right_absolute_processing.width_idx,
                out_column=self.cfg.action_right_absolute_processing.out_column,
                forward_frames=self.cfg.action_right_absolute_processing.forward_frames,
                separate_gripper=self.cfg.action_right_absolute_processing.separate_gripper,
                gripper_column=self.cfg.action_right_absolute_processing.gripper_column,
            )

        # Apply gripper normalization if enabled
        if self.cfg.gripper_normalization.enabled:
            self.process_gripper_normalization(
                only_flip_action=self.cfg.gripper_normalization.only_flip_action,
                if_binary_state=self.cfg.gripper_normalization.if_binary_state,
                if_binary_action=self.cfg.gripper_normalization.if_binary_action,
                gripper_state_range=self.cfg.gripper_normalization.gripper_state_range,
                gripper_action_range=self.cfg.gripper_normalization.gripper_action_range,
                gripper_action_threshold=self.cfg.gripper_normalization.gripper_action_threshold,
            )

    def process_gripper_normalization(
        self,
        only_flip_action: bool = False,
        if_binary_state: bool = False,
        if_binary_action: bool = True,
        gripper_state_range: tuple = (0, 85),
        gripper_action_range: tuple = (0, 1),
        gripper_action_threshold: float = 0.7,
    ):
        """
        Binary classification for gripper state and action. (if_binary_state and if_binary_action)
        Auto search "ACTION_PREFIX" and "OBS_STATE_PREFIX" at data.

        Note:
        - Action is reversed: larger action value -> smaller gripper width
        - State is direct: larger state value -> larger gripper width
        """
        if not self.parquet_files:
            logging.error("No parquet files loaded. Please call load_data first.")
            return

        state_min, state_max = gripper_state_range
        action_min, action_max = gripper_action_range

        for parquet_file in tqdm(
            self.parquet_files, desc="Processing gripper normalization"
        ):
            try:
                df = pd.read_parquet(parquet_file)

                # Automatically identify action and state columns
                action_columns = [
                    col for col in df.columns if col.startswith(ACTION_PREFIX)
                ]
                state_columns = [
                    col for col in df.columns if col.startswith(OBS_STATE_PREFIX)
                ]

                if not action_columns and not state_columns:
                    logging.warning(
                        f"No action or state columns found in {parquet_file}"
                    )
                    continue

                modified = False

                # Process action columns
                for col in action_columns:
                    if col not in df.columns:
                        continue

                    # Extract gripper width from action (last element)
                    def _process_action_gripper(x):
                        if isinstance(x, (list, tuple, np.ndarray)):
                            action_array = np.array(x)
                            if len(action_array) == 0:
                                return x

                            # Extract width (last element)
                            width = float(action_array[-1])

                            if only_flip_action:
                                action_array[-1] = 1.0 - width
                            elif if_binary_action:
                                # Binary classification for action
                                # Since action is reversed (large action -> small width),
                                # we check if action < threshold (meaning gripper is open/wide)
                                # Typically, action values are normalized to [0, 1]
                                # action < 0.5 means gripper is open (width is large)
                                # action >= 0.5 means gripper is closed (width is small)
                                binary_width = (
                                    1.0 if width < gripper_action_threshold else 0.0
                                )
                                action_array[-1] = binary_width
                            else:
                                # Normalize action to [0, 1] range if not already
                                normalized_width = np.clip(
                                    (width - action_min) / (action_max - action_min),
                                    0,
                                    1,
                                )
                                action_array[-1] = normalized_width

                            return action_array.tolist()
                        else:
                            # Scalar case (single gripper value)
                            width = float(x)
                            if if_binary_action:
                                return 0.0 if width < 0.5 else 1.0
                            else:
                                return np.clip(
                                    (width - action_min) / (action_max - action_min),
                                    0,
                                    1,
                                )

                    df[col] = df[col].apply(_process_action_gripper)
                    modified = True
                    logging.info(
                        f"Processed action column: {col} (binary={if_binary_action})"
                    )

                # Process state columns
                for col in state_columns:
                    if col not in df.columns:
                        continue

                    # Extract gripper width from state (last element)
                    # Note: state is derived from action and is already in [0, 1] range
                    def _process_state_gripper(x):
                        if isinstance(x, (list, tuple, np.ndarray)):
                            state_array = np.array(x)
                            if len(state_array) == 0:
                                return x

                            # Extract width (last element) - already in [0, 1] range
                            # First denormalize by multiplying with state_max
                            width = float(state_array[-1]) * state_max

                            if if_binary_state:
                                # Binary classification for state
                                # Since state is direct (large state -> large width),
                                # we check if state > threshold (meaning gripper is open/wide)
                                # Use middle of range as threshold
                                threshold = (state_min + state_max) / 2
                                binary_width = 1.0 if width > threshold else 0.0
                                state_array[-1] = binary_width
                            else:
                                # Normalize state to [0, 1] range
                                normalized_width = np.clip(
                                    (width - state_min) / (state_max - state_min), 0, 1
                                )
                                state_array[-1] = normalized_width

                            return state_array.tolist()
                        else:
                            # Scalar case (single gripper value)
                            # First denormalize by multiplying with state_max
                            width = float(x) * state_max
                            if if_binary_state:
                                threshold = (state_min + state_max) / 2
                                return 1.0 if width > threshold else 0.0
                            else:
                                return np.clip(
                                    (width - state_min) / (state_max - state_min), 0, 1
                                )

                    df[col] = df[col].apply(_process_state_gripper)
                    modified = True
                    logging.info(
                        f"Processed state column: {col} (binary={if_binary_state})"
                    )

                if modified:
                    df.to_parquet(parquet_file, index=False)
                    logging.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logging.error(
                    f"Error processing gripper normalization in {parquet_file.name}: {e}"
                )

        logging.info("Gripper normalization completed!")

        # Update post_process flag
        self._update_post_process_flag()

    def process_abs_action_right(
        self,
        width_idx: int = -1,
        out_column: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
        forward_frames: int = 10,
        separate_gripper: bool = False,
        gripper_column: str = f"{OBS_STATE_PREFIX}_gripper_{RIGHT_SUFFIX}",
    ):
        """
        1. forward frames action_right and overwrite action right
        2. change action right key to out_column (or split into state + gripper columns if separate_gripper=True)

        Args:
            width_idx: Index of gripper width in action array
            out_column: Column name for state (9D if separated, 10D otherwise)
            forward_frames: Number of frames to shift forward
            separate_gripper: If True, split state (9D) and gripper (1D) into separate columns
            gripper_column: Column name for gripper when separated
        """
        if not self.parquet_files:
            logging.error("No parquet files loaded. Please call load_data first.")
            return

        if forward_frames < 0:
            raise ValueError("forward_frames must be >= 0")

        for parquet_file in tqdm(
            self.parquet_files, desc="Processing absolute action_right"
        ):
            try:
                df = pd.read_parquet(parquet_file)

                if "action_right" not in df.columns:
                    logging.warning(f"No action_right column found in {parquet_file}")
                    continue

                n = len(df)
                if n == 0:
                    if separate_gripper:
                        df[out_column] = []
                        df[gripper_column] = []
                    else:
                        df[out_column] = []
                    df.to_parquet(parquet_file, index=False)
                    continue

                # Step 1: Save current action_right, potentially splitting state and gripper
                if separate_gripper:
                    # Split into state (9D) and gripper (1D)
                    def _split_action(x):
                        if isinstance(x, (list, tuple, np.ndarray)):
                            action_array = np.array(x)
                            state = action_array[:9].tolist()  # First 9 elements
                            gripper = float(action_array[width_idx])  # Last element
                            return state, gripper
                        else:
                            return [x], float(x)

                    split_data = df["action_right"].apply(_split_action)
                    df[out_column] = split_data.apply(lambda x: x[0])
                    df[gripper_column] = split_data.apply(lambda x: x[1])
                else:
                    # Keep as 10D combined
                    df[out_column] = df["action_right"].copy()

                # Step 2: Shift action_right forward by forward_frames
                # Use pandas shift with negative value to shift forward in time
                shifted_action = df["action_right"].shift(-forward_frames)

                # Fill the last forward_frames positions with the last valid value
                if n > forward_frames:
                    last_action = df["action_right"].iloc[-1]
                    for i in range(n - forward_frames, n):
                        shifted_action.iloc[i] = last_action
                else:
                    # If n <= forward_frames, fill all NaN with the last value
                    if n > 0:
                        last_action = df["action_right"].iloc[-1]
                        shifted_action = shifted_action.fillna(last_action)

                # Overwrite action_right with shifted version
                df["action_right"] = shifted_action

                df.to_parquet(parquet_file, index=False)
                logging.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logging.error(f"Error processing {parquet_file.name}: {e}")

        logging.info(f"Adding post_process key to info.json")

        # Add feature information to info.json
        if separate_gripper:
            # Add separate features for state (9D) and gripper (1D)
            self._add_feature_to_info(out_column, shape=[9], rep="rotation_6d")
            self._add_feature_to_info(gripper_column, shape=[1], rep=None)
            logging.info(f"Split into {out_column} (9D) and {gripper_column} (1D)")
        else:
            # Add combined feature (10D)
            self._add_feature_to_info(out_column, shape=[10], rep="rotation_6d")

        # Update post_process flag
        self._update_post_process_flag()

        logging.info("Absolute action right processing completed!")

    def process_rel_action_right(
        self,
        width_idx: int = -1,
        out_column1: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
        out_column2: str = f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}_wrt_start",
        forward_frames: int = 10,
        separate_gripper: bool = False,
        gripper_column1: str = f"{OBS_STATE_PREFIX}_gripper_{RIGHT_SUFFIX}",
    ):
        """
        1. The action right previous 9 element remain unchanged; the last element is the width value, multiply by 4, clip to 0-1, denormalize to 0-87；these assign to same timestamp as out_column1 (or split if separate_gripper=True)
        2. Calculate relative position [0:3] and relative rotation 6d [3:9] with respect to the start of the sequence, combine as relative position + relative rotation 6d (9 elements total), assign to same timestamp as out_column2
        3. Binary classify the width value (>0.1 -> 1.0, else -> 0.0), shift the entire action_right sequence (all 10 elements) forward by forward_frames and overwrite action_right

        Args:
            width_idx: Index of gripper width in action array
            out_column1: Column name for state (9D if separated, 10D otherwise)
            out_column2: Column name for relative state (always 9D)
            forward_frames: Number of frames to shift forward
            separate_gripper: If True, split state (9D) and gripper (1D) into separate columns
            gripper_column1: Column name for gripper when separated
        """
        if not self.parquet_files:
            logging.error("No parquet files loaded. Please call load_data first.")
            return

        if forward_frames < 0:
            raise ValueError("forward_frames must be >= 0")

        for parquet_file in tqdm(self.parquet_files, desc="Processing action_right"):
            try:
                df = pd.read_parquet(parquet_file)

                if "action_right" not in df.columns:
                    logging.warning(f"No action_right column found in {parquet_file}")
                    continue

                n = len(df)
                if n == 0:
                    df[out_column1] = []
                    df[out_column2] = []
                    if separate_gripper:
                        df[gripper_column1] = []
                    df.to_parquet(parquet_file, index=False)
                    continue

                # Helper function to extract action components
                def _get_action_components(x):
                    if isinstance(x, (list, tuple, np.ndarray)):
                        action_array = np.array(x)
                        return action_array[:9], float(
                            action_array[width_idx]
                        )  # first 9 elements, width
                    else:
                        return np.array([x]), float(x)  # scalar case

                # Extract action components for all rows
                action_components = df["action_right"].apply(_get_action_components)

                # Separate the first 9 elements and width values
                first_9_elements = [comp[0] for comp in action_components]
                width_series = pd.Series([comp[1] for comp in action_components])

                # Process 1: Keep first 9 elements unchanged, process width (multiply by 4, clip, denormalize)
                processed_width_1 = np.clip(width_series * 4, 0, 1)
                denormalized_width_1 = 87 - processed_width_1 * 87

                # Create output for out_column1 based on separate_gripper flag
                if separate_gripper:
                    # Save only 9D state to out_column1
                    out_column1_data = []
                    for i, first_9 in enumerate(first_9_elements):
                        if len(first_9) >= 9:
                            out_column1_data.append(first_9[:9].tolist())
                        else:
                            out_column1_data.append(first_9.tolist())
                    df[out_column1] = out_column1_data

                    # Save gripper separately to gripper_column1
                    df[gripper_column1] = denormalized_width_1.tolist()
                else:
                    # Combine first 9 elements with processed width for out_column1 (10D)
                    out_column1_data = []
                    for i, first_9 in enumerate(first_9_elements):
                        if len(first_9) >= 9:
                            combined = np.concatenate(
                                [first_9[:9], [denormalized_width_1.iloc[i]]]
                            )
                        else:
                            combined = np.concatenate(
                                [first_9, [denormalized_width_1.iloc[i]]]
                            )
                        out_column1_data.append(combined.tolist())
                    df[out_column1] = out_column1_data

                # Process 2: Calculate relative position and rotation with respect to start
                if n > 0 and len(first_9_elements[0]) >= 9:
                    # Get the first frame as reference - construct 9D input [position + rotation_6d]
                    first_9d = np.array(first_9_elements[0][:9])
                    first_transform = Transform.from_rep(
                        first_9d, from_rep="rotation_6d"
                    )

                    out_column2_data = []
                    for first_9 in first_9_elements:
                        if len(first_9) >= 9:
                            # Construct 9D input [position + rotation_6d]
                            current_9d = np.array(first_9[:9])
                            current_transform = Transform.from_rep(
                                current_9d, from_rep="rotation_6d"
                            )

                            # Calculate relative transform: current * first^(-1)
                            relative_transform = (
                                current_transform * first_transform.inverse()
                            )

                            # Convert back to 9D representation (relative position + relative rotation 6d)
                            relative_9d = relative_transform.to_rep(
                                to_rep="rotation_6d"
                            )

                            out_column2_data.append(relative_9d.tolist())
                        else:
                            out_column2_data.append(
                                [0.0] * 9
                            )  # fallback for relative position + 6D rotation

                    df[out_column2] = out_column2_data
                else:
                    # Fallback for empty or insufficient data
                    df[out_column2] = [[0.0] * 9] * n

                # Process 3: Shift entire action_right forward by forward_frames
                # Binary classification for gripper: >0.1 -> 1.0, else -> 0.0
                processed_width_3 = (width_series > 0.1).astype(float)

                # Debug: Log original vs processed width for first few entries
                if len(processed_width_3) > 0:
                    logging.debug(f"File: {parquet_file.name}")
                    logging.debug(
                        f"Original width (first 5): {width_series.head().tolist()}"
                    )
                    logging.debug(
                        f"Processed width (first 5): {processed_width_3.head().tolist()}"
                    )

                # Create DataFrame for easier shifting of all components
                action_df = pd.DataFrame(
                    first_9_elements, columns=[f"elem_{i}" for i in range(9)]
                )
                action_df["width"] = processed_width_3

                # Shift the entire action_right (all 10 elements) forward by forward_frames
                shifted_action_df = action_df.shift(-forward_frames)

                # Fill the last forward_frames positions with the last values
                if n > forward_frames:
                    last_row = action_df.iloc[-1]
                    for col in shifted_action_df.columns:
                        shifted_action_df.iloc[
                            -forward_frames:, shifted_action_df.columns.get_loc(col)
                        ] = last_row[col]
                else:
                    # If n <= forward_frames, fill all NaN with the last values
                    if n > 0:
                        last_row = action_df.iloc[-1]
                        shifted_action_df = shifted_action_df.fillna(last_row)

                # Debug: Log shift effect
                if len(shifted_action_df) > 0:
                    logging.debug(
                        f"After shift(-{forward_frames}) width (first 5): {shifted_action_df['width'].head().tolist()}"
                    )
                    logging.debug(
                        f"After shift(-{forward_frames}) elem_0 (first 5): {shifted_action_df['elem_0'].head().tolist()}"
                    )

                # Convert back to list format for action_right
                updated_action_right = []
                for i in range(len(shifted_action_df)):
                    row = shifted_action_df.iloc[i]
                    # Reconstruct the 10-element action_right
                    combined = [row[f"elem_{j}"] for j in range(9)] + [row["width"]]
                    updated_action_right.append(combined)

                df["action_right"] = updated_action_right

                df.to_parquet(parquet_file, index=False)
                logging.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logging.error(f"Error processing {parquet_file.name}: {e}")

        logging.info(f"Adding post_process key to info.json")

        # Add feature information to info.json for output columns
        if separate_gripper:
            # out_column1: [position(3) + rotation_6d(6)] = 9 elements
            self._add_feature_to_info(out_column1, shape=[9], rep="rotation_6d")
            # gripper_column1: [gripper(1)] = 1 element
            self._add_feature_to_info(gripper_column1, shape=[1], rep=None)
            logging.info(f"Split into {out_column1} (9D) and {gripper_column1} (1D)")
        else:
            # out_column1: [position(3) + rotation_6d(6) + gripper(1)] = 10 elements
            self._add_feature_to_info(out_column1, shape=[10], rep="rotation_6d")

        # out_column2: [relative_position(3) + relative_rotation_6d(6)] = 9 elements (always 9D)
        self._add_feature_to_info(out_column2, shape=[9], rep="rotation_6d")

        # Update post_process flag
        self._update_post_process_flag()

        logging.info("Action right processing completed!")

    def _add_feature_to_info(
        self,
        feature_name: str,
        dtype: str = "float32",
        shape: list = [1],
        names=None,
        rep: str = None,
    ):
        """
        Add feature information to info.json

        Args:
            feature_name: Name of the feature
            dtype: Data type of the feature
            shape: Shape of the feature
            names: Names of the dimensions
            rep: Representation type (e.g., "rotation_6d", "euler", etc.)
        """
        with open(self.info_file, "r") as f:
            info = json.load(f)

        feature_info = {
            "dtype": dtype,
            "shape": shape,
            "names": names,
        }

        # Add rep field if provided
        if rep is not None:
            feature_info["rep"] = rep

        info["features"][feature_name] = feature_info

        with open(self.info_file, "w") as f:
            json.dump(info, f, indent=4)

        logging.info(f"Added feature '{feature_name}' to info.json (rep={rep})")

    def _update_post_process_flag(self):
        """
        Update the post_process flag in info.json to True.
        """
        with open(self.info_file, "r") as f:
            info = json.load(f)

        info["post_process"] = True

        with open(self.info_file, "w") as f:
            json.dump(info, f, indent=4)

        logging.info("Updated post_process flag to True in info.json")

    def _update_offset_to_action_right(self, action: np.ndarray):
        """
        Update the action_right column to be the absolute value of the action_right column.
        """
        action = Transform.from_rep(action, from_rep="rotation_6d")

        tf_offset_umi_2 = Transform(
            rotation=Rotation.identity(),
            translation=np.array(
                [
                    self.cfg.action_right_offset.x_offset,
                    self.cfg.action_right_offset.y_offset,
                    self.cfg.action_right_offset.z_offset,
                ]
            ),
        )
        new_action = action * tf_offset_umi_2
        new_action = new_action.to_rep(to_rep="rotation_6d")

        return np.array(new_action)

    def apply_offset_to_all_action_right(self):
        """
        Apply the _update_offset_to_action_right transformation to all action_right data.
        """
        if not self.parquet_files:
            logging.error("No parquet files loaded. Please call load_data first.")
            return

        for parquet_file in tqdm(
            self.parquet_files, desc="Applying offset to action_right transformation"
        ):
            try:
                df = pd.read_parquet(parquet_file)

                if "action_right" not in df.columns:
                    logging.warning(f"No action_right column found in {parquet_file}")
                    continue

                n = len(df)
                if n == 0:
                    df.to_parquet(parquet_file, index=False)
                    continue

                # Apply the transformation to each action_right
                def _update_action_right_row(row):
                    action_right = row["action_right"]
                    if isinstance(action_right, (list, tuple, np.ndarray)):
                        # Convert to numpy array if it's not already
                        action_array = np.array(action_right[:-1])
                        # Apply the transformation
                        updated_action = self._update_offset_to_action_right(
                            action_array
                        )
                        updated_action = np.concatenate(
                            [updated_action, [action_right[-1]]]
                        )
                        return updated_action.tolist()
                    else:
                        # If it's already a scalar, return as is
                        return action_right

                # Apply the update to action_right column
                df["action_right"] = df.apply(_update_action_right_row, axis=1)

                df.to_parquet(parquet_file, index=False)
                logging.info(f"Saved: {parquet_file.name}")

            except Exception as e:
                logging.error(f"Error processing {parquet_file.name}: {e}")

        logging.info("Offset to action_right transformation completed!")

        # Update post_process flag
        self._update_post_process_flag()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    # init processor
    cfg = DataProcessorCfg()
    processor = DataProcessor(cfg)

    # Process data with all enabled methods
    processor.process(
        "/home/qtus-szx/workspace/junhao_code/projects/robot_data_collection/graph/data/UMI_300_2025-08-13-test"
    )
