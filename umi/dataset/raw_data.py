"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-18 12:36:09
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-24 11:37:53
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/data_preprocessor.py
Description:

"""

from __future__ import annotations

import cv2
import json
import warnings
import jsonlines
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from robot_common.robot_setups import RobotSetupConfig
from robot_common.data_transform.utils import convert_feature_meta_to_lerobot_features
from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager


class DataPreProcessor:
    """
    Processor for offline dataset with multi-camera support and flexible configuration.
    """

    def __init__(
        self,
        source_root: str | Path,
        output_root: str | Path,
        robot_type: str,
        repo_id: str,
        fps: int = 30,
        camera_configs: Dict[str, Dict] | None = None,
        timestamp_parser: Callable[[str], float] | None = None,
        state_preprocessor: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        alignment_method: str = "nearest",
        max_time_diff_ms: float = 50.0,
        parallel_processing: bool = False,
        max_workers: int = 4,
    ):
        """
        Args:
            source_root: Root directory containing raw data
            output_root: Output directory for aligned LeRobot dataset
            robot_type: Robot type identifier
            repo_id: Repository ID for the dataset
            fps: Target frames per second
            camera_configs: Configuration for each camera stream
                Example:
                {
                    "observation.image_head": {
                        "video_pattern": "episode_{episode_index:06d}_head.mp4",
                        "image_key": "observation_image_head"
                    },
                    "observation.image_wrist": {
                        "video_pattern": "episode_{episode_index:06d}_wrist.mp4",
                        "image_key": "observation_image_wrist"
                    }
                }
            timestamp_parser: Custom function to parse timestamp strings
            state_preprocessor: Custom function to preprocess state DataFrame
            alignment_method: Alignment method ("nearest" or "linear_interp")
            max_time_diff_ms: Maximum allowed time difference in milliseconds
            parallel_processing: Enable parallel episode processing
            max_workers: Number of parallel workers
        """
        self.source_root = Path(source_root)
        self.output_root = Path(output_root)
        self.robot_type = robot_type
        self.repo_id = repo_id
        self.fps = fps
        self.alignment_method = alignment_method
        self.max_time_diff_ms = max_time_diff_ms
        self.parallel_processing = parallel_processing
        self.max_workers = max_workers

        # Camera configuration
        if camera_configs is None:
            # Default single camera
            self.camera_configs = {
                "observation_image": {
                    "video_pattern": "episode_{episode_index:06d}.mp4",
                }
            }
        else:
            self.camera_configs = camera_configs

        # Custom parsers
        self.timestamp_parser = timestamp_parser or self._default_timestamp_parser
        self.state_preprocessor = state_preprocessor

        # Load robot configuration
        self.task_setup_config = RobotSetupConfig.get_task_config(robot_type)

        # Load episode metadata
        self.episodes_metadata = self._load_episodes_metadata()

        print(
            f"[AdvancedAligner] Initialized for {len(self.episodes_metadata)} episodes"
        )
        print(f"[AdvancedAligner] Cameras: {list(self.camera_configs.keys())}")
        print(
            f"[AdvancedAligner] Parallel: {parallel_processing} (workers: {max_workers})"
        )

    def _load_episodes_metadata(self) -> List[Dict]:
        """Load episodes.jsonl metadata."""
        episodes_file = self.source_root / "episodes.jsonl"
        if not episodes_file.exists():
            raise FileNotFoundError(f"episodes.jsonl not found at {episodes_file}")

        episodes = []
        with jsonlines.open(episodes_file) as reader:
            for episode in reader:
                episodes.append(episode)

        return sorted(episodes, key=lambda x: x["episode_index"])

    def _default_timestamp_parser(self, ts_str: str) -> float:
        """
        Default timestamp parser supporting multiple formats.
        """
        # Format 1: Unix timestamp (float or int)
        if isinstance(ts_str, (int, float)):
            return float(ts_str)

        # Format 2: String number
        try:
            return float(ts_str)
        except (ValueError, TypeError):
            pass

        # Format 3: ISO format with T
        if "T" in ts_str:
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            return dt.timestamp()

        # Format 4: Space-separated with hyphens in time (your format)
        parts = ts_str.split()
        if len(parts) == 2:
            date_part, time_part = parts
            # Fix time format: 20-52-41 -> 20:52:41
            time_fixed = time_part.replace("-", ":", 2)
            ts_str = f"{date_part} {time_fixed}"

        # Parse standard datetime format
        dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
        return dt.timestamp()

    def _extract_video_frames(
        self, video_path: Path, camera_key: str
    ) -> Tuple[List[np.ndarray], List[float], float]:
        """
        Extract frames from video.

        Returns:
            frames: List of frames as numpy arrays
            timestamps: List of relative timestamps (from 0)
            fps: Detected video FPS
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Get video properties
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if video_fps == 0:
            video_fps = self.fps
            warnings.warn(
                f"Could not detect FPS for {camera_key}, using target FPS: {self.fps}"
            )

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        # Generate timestamps
        timestamps = [i / video_fps for i in range(len(frames))]

        print(
            f"    [{camera_key}] Extracted {len(frames)} frames (FPS: {video_fps:.2f})"
        )
        return frames, timestamps, video_fps

    def _load_state_data(self, parquet_path: Path) -> pd.DataFrame:
        """Load and preprocess low-level state data."""
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

        df = pd.read_parquet(parquet_path)

        # Apply custom preprocessing if provided
        if self.state_preprocessor:
            df = self.state_preprocessor(df)

        print(f"    Loaded {len(df)} state samples")
        return df

    def _align_multi_camera_data(
        self,
        camera_frames: Dict[str, List[np.ndarray]],
        camera_timestamps: Dict[str, List[float]],
        state_df: pd.DataFrame,
        episode_start_ts: float,
    ) -> List[Dict]:
        """
        Align multiple camera streams with state data.

        Strategy: Use the camera with most frames as reference, align others to it.
        """
        # Find reference camera (most frames)
        ref_camera = max(camera_frames.keys(), key=lambda k: len(camera_frames[k]))
        ref_frames = camera_frames[ref_camera]
        ref_timestamps = camera_timestamps[ref_camera]

        print(f"    Using {ref_camera} as reference ({len(ref_frames)} frames)")

        aligned_frames = []

        # Convert relative timestamps to absolute
        ref_abs_timestamps = [episode_start_ts + t for t in ref_timestamps]

        # Get state timestamps
        if "timestamp" not in state_df.columns:
            raise ValueError("State data must have 'timestamp' column")

        state_timestamps = state_df["timestamp"].values

        # Align each reference frame
        for frame_idx, ref_ts in enumerate(ref_abs_timestamps):
            # Find closest state
            time_diffs = np.abs(state_timestamps - ref_ts)
            closest_state_idx = np.argmin(time_diffs)
            min_diff_ms = time_diffs[closest_state_idx] * 1000

            if min_diff_ms > self.max_time_diff_ms:
                continue

            # Build frame dict
            frame_dict = {
                "timestamp": ref_timestamps[frame_idx],  # Relative timestamp
            }

            # Add all camera images
            for cam_key in camera_frames.keys():
                cam_frames = camera_frames[cam_key]
                cam_ts = camera_timestamps[cam_key]

                # Find closest frame in this camera to reference timestamp
                if cam_key == ref_camera:
                    cam_frame_idx = frame_idx
                else:
                    # Align to reference timestamp
                    cam_time_diffs = np.abs(
                        np.array(cam_ts) - ref_timestamps[frame_idx]
                    )
                    cam_frame_idx = np.argmin(cam_time_diffs)

                    # Check if alignment is good
                    if cam_time_diffs[cam_frame_idx] > (self.max_time_diff_ms / 1000):
                        warnings.warn(
                            f"Frame {frame_idx}: Poor alignment for {cam_key} "
                            f"({cam_time_diffs[cam_frame_idx] * 1000:.1f}ms)"
                        )

                # Add frame to dict
                if cam_frame_idx < len(cam_frames):
                    frame_dict[cam_key] = cam_frames[cam_frame_idx]

            # Add state data
            state_row = state_df.iloc[closest_state_idx]
            for key in self.task_setup_config.dataset_features:
                dtype = self.task_setup_config.dataset_features[key]["dtype"]
                if dtype not in ["image", "video", "string"]:
                    if key in state_row.index:
                        value = state_row[key]
                        # Handle numpy arrays stored in parquet
                        if isinstance(value, (list, np.ndarray)):
                            frame_dict[key] = np.array(value)
                        else:
                            frame_dict[key] = value

            aligned_frames.append(frame_dict)

        print(f"    Aligned {len(aligned_frames)} frames")
        return aligned_frames

    def _create_dataset_manager(self) -> LeRobotDatasetManager:
        """Create LeRobotDatasetManager for output."""

        dataset_features = convert_feature_meta_to_lerobot_features(
            self.task_setup_config.dataset_features
        )

        dataset = LeRobotDatasetManager.create(
            repo_id=self.repo_id,
            fps=self.fps,
            root=self.output_root,
            robot_type=self.robot_type,
            features=dataset_features,
            use_videos=True,
            image_writer_threads=16,
            video_encode_method="cv2",
            live_upload=False,
        )

        return dataset

    def process_episode(
        self,
        episode_meta: Dict,
        parquet_path: Path,
        dataset: LeRobotDatasetManager,
    ) -> bool:
        """
        Process a single episode with multi-camera support.
        """
        ep_idx = episode_meta["episode_index"]
        print(f"\n[Episode {ep_idx}] Processing...")

        try:
            # Parse timestamps
            start_ts = self.timestamp_parser(episode_meta["start_timestamp"])
            stop_ts = self.timestamp_parser(episode_meta["stop_timestamp"])

            # Extract frames from all cameras
            camera_frames = {}
            camera_timestamps = {}

            for cam_key, cam_config in self.camera_configs.items():
                video_pattern = cam_config["video_pattern"]
                video_path = self.source_root / video_pattern.format(
                    episode_index=ep_idx
                )

                if not video_path.exists():
                    warnings.warn(f"Video not found for {cam_key}: {video_path}")
                    continue

                frames, timestamps, fps = self._extract_video_frames(
                    video_path, cam_key
                )
                camera_frames[cam_key] = frames
                camera_timestamps[cam_key] = timestamps

            if not camera_frames:
                print(f"[Episode {ep_idx}] No camera data found")
                return False

            # Load state data
            state_df = self._load_state_data(parquet_path)

            # Align all data
            aligned_frames = self._align_multi_camera_data(
                camera_frames,
                camera_timestamps,
                state_df,
                start_ts,
            )

            if len(aligned_frames) == 0:
                print(f"[Episode {ep_idx}] No aligned frames")
                return False

            # Add frames to dataset
            for frame_dict in aligned_frames:
                dataset.add_frame(frame_dict)

            # Prepare metadata
            additional_metadata = {
                "robot_type": self.robot_type,
                "quality": episode_meta.get("quality", "N/A"),
                "start_timestamp": episode_meta["start_timestamp"],
                "stop_timestamp": episode_meta["stop_timestamp"],
                "skill_switching_timestamps": episode_meta.get(
                    "skill_switching_timestamps", []
                ),
                "num_cameras": len(camera_frames),
            }

            # Save episode
            task_id = episode_meta.get("task_id", "unknown_task")
            success = dataset.save_episode(
                task=task_id,
                encode_videos=True,
                additional_metadata=additional_metadata,
            )

            if success:
                print(f"[Episode {ep_idx}] ✓ Saved ({len(aligned_frames)} frames)")
            else:
                print(f"[Episode {ep_idx}] ✗ Failed to save")

            return success

        except Exception as e:
            print(f"[Episode {ep_idx}] ✗ Error: {e}")
            import traceback

            traceback.print_exc()
            return False

    def process_all_episodes(
        self,
        parquet_pattern: str = "episode_{episode_index:06d}.parquet",
    ):
        """Process all episodes, optionally in parallel."""
        print(f"\n{'=' * 70}")
        print(f"Starting advanced offline dataset alignment")
        print(f"{'=' * 70}\n")

        # Create dataset manager
        dataset = self._create_dataset_manager()

        # Prepare processing function
        def process_single_episode(episode_meta):
            ep_idx = episode_meta["episode_index"]
            parquet_path = self.source_root / parquet_pattern.format(
                episode_index=ep_idx
            )

            if not parquet_path.exists():
                print(f"\n[Episode {ep_idx}] Parquet not found: {parquet_path}")
                return False

            return self.process_episode(episode_meta, parquet_path, dataset)

        # Process episodes
        if self.parallel_processing:
            # Parallel processing
            results = []
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(process_single_episode, ep_meta): ep_meta
                    for ep_meta in self.episodes_metadata
                }

                for future in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Processing episodes",
                ):
                    results.append(future.result())
        else:
            # Sequential processing
            results = []
            for episode_meta in tqdm(
                self.episodes_metadata, desc="Processing episodes"
            ):
                result = process_single_episode(episode_meta)
                results.append(result)

        success_count = sum(results)
        fail_count = len(results) - success_count

        # Consolidate dataset
        print(f"\n{'=' * 70}")
        print(f"Consolidating dataset...")
        print(f"{'=' * 70}\n")

        dataset.consolidate(run_compute_stats=False, keep_image_files=False)

        print(f"\n{'=' * 70}")
        print(f"Processing complete!")
        print(f"  Success: {success_count}/{len(self.episodes_metadata)}")
        print(f"  Failed:  {fail_count}/{len(self.episodes_metadata)}")
        print(f"  Output:  {self.output_root}")
        print(f"{'=' * 70}\n")


def main():
    """Example usage with multi-camera support"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Advanced offline data alignment with multi-camera support"
    )
    parser.add_argument("--source_root", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--robot_type", type=str, required=True)
    parser.add_argument("--repo_id", type=str, default="dataset/offline_aligned")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max_time_diff_ms", type=float, default=50.0)
    parser.add_argument(
        "--parallel", action="store_true", help="Enable parallel processing"
    )
    parser.add_argument("--max_workers", type=int, default=4)

    # Multi-camera configuration (JSON string)
    parser.add_argument(
        "--camera_config",
        type=str,
        help='JSON string for camera config, e.g., \'{"cam1": {"video_pattern": "ep{episode_index:06d}_cam1.mp4"}}\'',
    )

    args = parser.parse_args()

    # Parse camera config if provided
    camera_configs = None
    if args.camera_config:
        camera_configs = json.loads(args.camera_config)

    # Create aligner
    reader = RawDataReader(
        source_root=args.source_root,
        output_root=args.output_root,
        robot_type=args.robot_type,
        repo_id=args.repo_id,
        fps=args.fps,
        camera_configs=camera_configs,
        max_time_diff_ms=args.max_time_diff_ms,
        parallel_processing=args.parallel,
        max_workers=args.max_workers,
    )

    # Process all episodes
    reader.process_all_episodes()


if __name__ == "__main__":
    main()
