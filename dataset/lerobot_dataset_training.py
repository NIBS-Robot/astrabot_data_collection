"""
Author: Adapted from LeRobotDataset
Date: 2025-01-14 15:47:06
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-11 18:47:42
FilePath: /code/policy_learning_pipline/robot_learning/dataset/lerobot_dataset.py
Description:
1. Training dataset using single lerobot dataset
"""

import logging
import os
import shutil
from termcolor import colored
from pathlib import Path
from typing import Callable, Dict, List, Any
import datasets
import numpy as np
import torch
import torch.utils
from datasets import load_dataset
from tqdm import tqdm
from functools import cached_property
from collections import defaultdict
from common.dataset.base_dataset import BaseDataset
from common.utils.pytorch_util import dict_apply
from common.dataset.dataset_utils.normalize_util import (
    array_to_stats,
    calculate_dataset_statistics,
)
from common.dataset.dataset_utils.utils import (
    DEFAULT_IMAGE_PATH,
    STATS_PATH,
    ACTION_STATS_PATH,
    check_delta_timestamps,
    check_timestamps_sync,
    check_version_compatibility,
    check_stats_compatibility,
    get_delta_indices,
    get_episode_global_index,
    get_hf_features_from_features,
    hf_transform_to_torch,
    write_json,
    prepare_timestamps,
    serialize_dict,
)
from common.dataset.dataset_utils.video_utils import (
    get_frames_by_indices,
    encode_video_frames_cv2,
)
from common.dataset.dataset_utils.video_cache import (
    VideoSharedCache,
    VideoCache,
    VideoFileCache,
)
from common.utils.torchvision_util import ImageTransforms
from common.dataset.lerobot_dataset_meta import LeRobotDatasetMetadata
from common.constants import (
    OBS_PREFIX,
    ACTION,
    PROMPT_PREFIX,
)
from common.data_structs import PoseGripperAction
from common.utils.transform_util import Transform

# For maintainers, see lerobot/common/datasets/push_dataset_to_hub/CODEBASE_VERSION.md
CODEBASE_VERSION = "v2.0"
LEROBOT_HOME = Path(os.getenv("LEROBOT_HOME", "~/.cache/dataset")).expanduser()


class LeRobotSingleDataset(BaseDataset):
    def __init__(
        self,
        repo_id: str,
        *,
        root: str | Path | None = None,
        episodes: List[int] | str | None = None,
        image_augmentation: ImageTransforms | None = None,
        dataset_postprocess: Callable | None = None,
        n_obs_steps: int | None = 1,
        action_horizon: int | None = 1,
        sample_fps: float | None = None,
        tolerance_s: float = 1e-4,
        use_relative_action: bool = False,
        action_relative_to_pose: Dict[str, str] | None = None,
        load_additional_info: bool = True,
        load_prompt: bool = True,
        # load_action_keys: List[str] | None = None,  # TODO: Remove this.
        video_backend: str | None = "decord",
        cache_frame_size: tuple[int, int] | None = None,
        cache_video_workers: int | None = None,
        validity_labels_filter: List[str] = [
            "smooth",
            "corrected",
        ],  # This will be episode level filter.
        normalize_images: bool = True,  # Whether to normalize the images from 0-255 to 0-1.
        long_horizon_training: bool = True,  # Using the skill metadata for training.
        tolerant_missing_features: bool = False,  # TODO(policy): experimental design of handling missing features.
    ):
        """Initialize the LeRobotSingleDataset.

        Args:
            repo_id (str): The repository ID of the dataset.
            root (str | Path | None, optional): The root directory of the dataset. Defaults to None.
            episodes (List[int] | str | None, optional): The episodes to load. Defaults to None.
            image_augmentation (ImageTransforms | None, optional): The image augmentation to apply. Defaults to None.
            dataset_postprocess (Callable | None, optional): The dataset postprocess to apply. Defaults to None.
            n_obs_steps (int | None, optional): The number of observation steps. Defaults to 1.
            action_horizon (int | None, optional): The action horizon. Defaults to 1.
            sample_fps (float | None, optional): The sample FPS. Defaults to None.
            tolerance_s (float, optional): The tolerance for the timestamps. Defaults to 1e-4.
            use_relative_action (bool, optional): Whether to use relative action. Defaults to False.
            action_relative_to_pose (Dict[str, str] | None, optional): The action relative to pose. Defaults to None.
            load_additional_info (bool, optional): Whether to load additional info. Defaults to True.
            load_prompt (bool, optional): Whether to load the prompt. Defaults to True.
            cache_frame_size (tuple[int, int] | None, optional): The cache frame size. Only works with cache_video_frames. Defaults to None.
            cache_video_workers (int | None, optional): The cache video workers. Only works with cache_video_frames. Defaults to None.
            validity_labels_filter (List[str], optional): The validity labels filter. Defaults to [ "success", "recovered", ].
            normalize_images (bool, optional): Whether to normalize the images. Defaults to True.
            long_horizon_training (bool, optional): Whether to use long horizon training. Defaults to True.
        """
        super().__init__()
        self.repo_id = repo_id
        if isinstance(root, str):
            self.root = Path(root)
        else:
            self.root = root
        self.tolerance_s = tolerance_s
        self.image_transforms = image_augmentation
        self.dataset_postprocess = dataset_postprocess
        self.load_prompt = load_prompt
        self.load_additional_info = load_additional_info
        self.action_relative_to_pose = action_relative_to_pose
        self.use_relative_action = use_relative_action
        self.normalize_images = normalize_images
        assert video_backend in [
            "decord",
            "cache_all",
            "cache_zarr",
            "opencv",
        ], (
            f"Invalid video backend: {video_backend}, should be one of ['decord', 'pyav', 'cache_all', 'cache_zarr', 'opencv']"
        )
        self.video_backend = video_backend
        self.cache_video_frames = video_backend in ["cache_all", "cache_zarr"]
        if self.cache_video_frames:
            self.cache_video_workers = cache_video_workers if cache_video_workers else 4
            self.cache_frame_size = cache_frame_size

        self.long_horizon_training = long_horizon_training
        # Define keys to load from the dataset.
        self.meta = LeRobotDatasetMetadata(
            self.repo_id,
            self.root,
            local_files_only=True,
            load_skill_metadata=self.long_horizon_training,
        )
        # Load dataset action and pose representations.
        self.dataset_action_rep = self.meta.action_repr
        self.dataset_pose_rep = self.meta.pose_repr
        self.query_parquet_only = False  # load only low-dim features.

        # Prepare episodes to load.
        if isinstance(episodes, str):
            # Handle the string format, e.g., "-300:-1" or 0:100
            slice_elements = episodes.split(":")
            if len(slice_elements) == 2:
                start, end = slice_elements
                step = 1
            elif len(slice_elements) == 3:
                start, end, step = slice_elements
            else:
                raise ValueError(f"Invalid episode string: {episodes}")
            episode_indices = np.arange(self.meta.total_episodes)
            slices = slice(int(start), int(end), int(step))
            episodes = episode_indices[slices].tolist()

        if validity_labels_filter is not None:
            # TODO(Siyuan): Put the episode level filter here.
            quality_labels = self.meta.get_quality_labels()
            filtered_episodes = []
            for label in validity_labels_filter:
                filtered_episodes.extend(quality_labels[label])
            if episodes is None:
                episodes = filtered_episodes
            else:
                episodes = [
                    episode for episode in episodes if episode in filtered_episodes
                ]
            episodes.sort()

        self.episodes = episodes if episodes is not None else self.meta.episodes
        logging.info(
            f"Loading episodes: {len(self.episodes)}, dataset total episodes: {self.meta.total_episodes}"
        )

        self.delta_indices = None
        if sample_fps is not None:
            self.delta_timestamps = prepare_timestamps(
                sample_fps, action_horizon, n_obs_steps
            )
            logging.info(f"delta_timestamps: {self.delta_timestamps}")
            check_delta_timestamps(self.delta_timestamps, self.fps, self.tolerance_s)
            self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)
            logging.info(f"delta_indices: {self.delta_indices}")

        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )

        self.consolidated = self.meta.stats is not None
        if self.consolidated:
            # Check if the stats are compatible with the current codebase.
            if not check_stats_compatibility(self.meta):
                self._compute_stats()
        else:
            self.consolidate()

        # Action stats is related to the policy setup so should be computed here.
        self._prepare_action_stats(sample_fps, action_horizon, n_obs_steps)

        check_version_compatibility(self.repo_id, self.meta._version, CODEBASE_VERSION)
        check_timestamps_sync(
            self.hf_dataset, self.episode_data_index, self.fps, self.tolerance_s
        )

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.meta.fps

    @property
    def num_frames(self) -> int:
        """Number of frames in selected episodes."""
        return (
            len(self.hf_dataset)
            if self.hf_dataset is not None
            else self.meta.total_frames
        )

    @property
    def num_episodes(self) -> int:
        """Number of episodes selected."""
        return (
            len(self.episodes)
            if self.episodes is not None
            else self.meta.total_episodes
        )

    @property
    def features(self) -> Dict[str, Dict]:
        return self.meta.features

    @property
    def hf_features(self) -> datasets.Features:
        """Features of the hf_dataset."""
        if self.hf_dataset is not None:
            return self.hf_dataset.features
        else:
            return get_hf_features_from_features(self.features)

    def cache_video(self):
        """
        If using video cacheing.
        """
        if not self.cache_video_frames:
            return
        if len(self.meta.video_keys) > 0:
            self.video_cache = None
            if self.video_backend == "cache_current":
                # TODO: Untested.
                logging.info("Use dynamic cache for video frames.")
                self.video_cache = VideoSharedCache(size=tuple(self.cache_frame_size))
            elif self.video_backend == "cache_all":
                self.video_cache = VideoCache(
                    size=tuple(self.cache_frame_size),
                    num_workers=self.cache_video_workers,
                )
                episodes_to_cache = (
                    self.episodes
                    if self.episodes is not None
                    else range(self.meta.total_episodes)
                )
                logging.info("Caching video frames to memory.")
                self.video_cache.load(
                    episodes_to_cache, self.meta, self.meta.video_keys
                )
            elif self.video_backend == "cache_zarr":
                self.video_cache = VideoFileCache(
                    size=tuple(self.cache_frame_size),
                    num_workers=self.cache_video_workers,
                    cache_dir=self.root / "video_cache",
                )
                episodes_to_cache = (
                    self.episodes
                    if self.episodes is not None
                    else range(self.meta.total_episodes)
                )
                logging.info(
                    "Caching video to zarr.DirectoryStore at {self.root / 'video_cache'}."
                )
                self.video_cache.load(
                    episodes_to_cache, self.meta, self.meta.video_keys
                )
            else:
                logging.info("Using online query for video frames.")

    def load_hf_dataset(self) -> datasets.Dataset:
        """
        hf_dataset contains all the observations, states, actions, rewards, etc.

        this can filter only the episode level labels.
        """
        if self.episodes is None:
            # Load the entire dataset.
            path = str(self.root / "data")
            hf_dataset = load_dataset("parquet", data_dir=path, split="train")
        else:
            # Load the selected episodes - used to exclude discarded episodes.
            files = [
                str(self.root / self.meta.get_data_file_path(ep_idx))
                for ep_idx in self.episodes
            ]
            hf_dataset = load_dataset("parquet", data_files=files, split="train")
        hf_dataset.set_transform(hf_transform_to_torch)
        return hf_dataset

    def update_delta_timestamps(
        self, delta_timestamps: Dict[str, List[float]] | None = None
    ):
        # TODO: Not updated to new format.
        self.delta_timestamps = delta_timestamps
        check_delta_timestamps(self.delta_timestamps, self.fps, self.tolerance_s)
        self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)

    def get_episode_frame(self, episode: int, frame: int, keys: str = None):
        """
        Get frame using local index within the episode. Currently returns low-dim only.
        This function is currently used by mimic dataset to get the initial states.
        """
        # index of the episode in self.episodes
        ep_index_loaded = (
            self.episodes.index(episode) if self.episodes is not None else episode
        )

        ep_start = self.episode_data_index["from"][ep_index_loaded]
        ep_end = self.episode_data_index["to"][ep_index_loaded]

        global_frame_index = ep_start + frame
        assert global_frame_index < ep_end, (
            f"invalid frame index {frame} for episode {episode} of length {ep_start - ep_end}."
        )

    def _get_global_hf_query_indices(
        self,
        idx: int,
        ep_idx_loaded: int,
        ep_idx: int,
    ) -> tuple[Dict[str, List[int | bool]], Dict[str, List[bool]]]:
        """
        Get the query indices and padding in global frame index in the loaded dataset order.
        For long horizon training, this method uses breakpoints provided by get_episode_global_index_long_horizon
        to identify sub-task boundaries.

        Returns:
            query_indices (Dict[str, List[int | bool]]): {"observation": [...], "action": [...]}
            padding (Dict[str, List[bool]]): {"observation": [...], "action": [...]}
        """
        ep_start = self.episode_data_index["from"][ep_idx_loaded]
        ep_end = self.episode_data_index["to"][ep_idx_loaded]
        skill_breakpoints = None

        # When using long horizon training, get the sub-task segment boundaries
        if self.long_horizon_training:
            # Get skill_breakpoints for this episode - safely access with default None
            # TODO(Siyuan): Udpate the way of getting breakpoints after the skill breakpoint labeling is updated.
            try:
                skill_breakpoints = self.meta.episodes[ep_idx]["frame_labels"]["skill"]["breakpoints"]
            except KeyError:
                # Rolling back to old format.
                skill_breakpoints = self.meta.episodes[ep_idx].get("breakpoints", None)
            assert skill_breakpoints is not None, f"No breakpoints found for episode {ep_idx}"

            local_idx = idx - ep_start.item()

            insert_pos = np.searchsorted(skill_breakpoints, local_idx, side='right')
            if insert_pos == 0:
                segment_start = 0
                segment_end = skill_breakpoints[0]
            elif insert_pos == len(skill_breakpoints):
                segment_start = skill_breakpoints[-1]
                segment_end = 0
            else:
                segment_start = skill_breakpoints[insert_pos - 1]
                segment_end = skill_breakpoints[insert_pos]

            # Use sub-task boundaries for padding calculation
            ep_start_item = ep_start.item()
            ep_end_item = ep_end.item()

            # Calculate segment boundaries
            global_segment_start = ep_start_item + segment_start
            if segment_end > 0:
                global_segment_end = ep_start_item + segment_end
            else:
                global_segment_end = ep_end_item
        else:
            global_segment_start = ep_start.item()
            global_segment_end = ep_end.item()

        # The only change - use scalar values for calculation
        query_indices = {
            key: [
                max(
                    global_segment_start,
                    min(global_segment_end - 1, idx + delta),
                )
                for delta in delta_idx
            ]
            for key, delta_idx in self.delta_indices.items()
        }

        padding = None
        if self.load_additional_info:
            # # TODO: currently only returns `action_is_pad` and `observation_is_pad`.
            # # If we need more fine-grained padding, we can return more keys here.
            padding = {  # Pad values outside of current episode range
                f"{key}_is_pad": torch.BoolTensor(
                    [
                        (idx + delta < global_segment_start)
                        | (idx + delta >= global_segment_end)
                        for delta in delta_idx
                    ]
                )
                for key, delta_idx in self.delta_indices.items()
            }
        return query_indices, padding

    def _get_video_query_indices(
        self,
        idx: int,
        ep_idx_loaded: int,
    ) -> List[int]:
        """
        Get the query indices within the current episode.

        Returns:
            query_video_indices (List[int]): [...], the indices of the video frames to query.
        """
        ep_start = self.episode_data_index["from"][ep_idx_loaded]
        if self.delta_indices is None:
            return [idx - ep_start.item()]  # Local frame index in the current episode.
        ep_end = self.episode_data_index["to"][ep_idx_loaded]
        local_delta_indices = [
            max(ep_start.item(), min(ep_end.item() - 1, idx + delta)) - ep_start.item()
            for delta in self.delta_indices[OBS_PREFIX]
        ]
        return local_delta_indices

    def _get_video_query_timestamps(
        self,
        current_ts: float,
        query_indices: Dict[str, List[int]] | None = None,
    ) -> List[float]:
        """
        Get the query timestamps for the video keys.

        Returns:
            query_timestamps (List[float]): [...], the timestamps of the video frames to query.
        """
        if query_indices is not None:
            timestamps = self.hf_dataset.select(query_indices[OBS_PREFIX])["timestamp"]
            query_timestamps = torch.stack(timestamps).tolist()
        else:
            query_timestamps = [current_ts]
        return query_timestamps

    def _query_hf_dataset(self, query_indices: Dict[str, List[int]]) -> Dict:
        """
        Query all the keys in the hf dataset except for video keys.
        We simplified the query by assuming all observation keys share the same query_indices (same num of obs steps),
        while the action key has its own query_indices.

        Args:
            query_indices (Dict[str, List[int]]): {"observation": [...], "action": [...]}

        Returns:
            Dict: {"feature_key": torch.Tensor, ..., "action": torch.Tensor}
        """
        query_result = {}

        observation_query = self.hf_dataset.select(query_indices[OBS_PREFIX])
        for key in self.meta.state_keys + self.meta.image_keys:
            key_query_result = torch.stack(observation_query[key])
            if key_query_result.ndim == 1:
                key_query_result = key_query_result.unsqueeze(-1)
            query_result[key] = key_query_result

        action_query = self.hf_dataset.select(query_indices[ACTION])
        for key in self.meta.action_keys:
            key_query_result = torch.stack(action_query[key])
            if key_query_result.ndim == 1:
                key_query_result = key_query_result.unsqueeze(-1)
            query_result[key] = key_query_result
        return query_result

    def _get_video_frames(self, ep_idx: int, query_indices: List[int]) -> Dict:
        """
        Get video frames from the video cache.

        Returns:
            Dict: {video_key: frames as tensor shaped (T, C, H, W)}
        """
        item = {}
        for video_key in self.meta.video_keys:
            video_path = self.root / self.meta.get_video_file_path(ep_idx, video_key)
            frames = get_frames_by_indices(
                video_path.as_posix(),
                query_indices,
                self.video_backend,
            )
            item[video_key] = frames
        return item

    def _add_padding_keys(self, item: Dict, padding: Dict[str, List[bool]]) -> Dict:
        for key, val in padding.items():
            item[key] = torch.BoolTensor(val)
        return item

    def _get_hf_dataset(self, idx, ep_index_loaded, ep_idx) -> tuple[Dict, Dict]:
        """Get items from the hf dataset, including all the keys except the video keys.

        Args:
            idx (int): Global frame index in the dataset.
            ep_index_in_dataset (int): this is the #th episode loaded in the dataset,
                not the actual episode index.
            action_relative_to_pose (str | None, optional): Override the action_relative_to_pose attribute if provided.
        Returns:
            tuple[Dict, Dict]: query_result, padding
        """
        query_indices, padding = self._get_global_hf_query_indices(
            idx, ep_index_loaded, ep_idx
        )
        query_result = self._query_hf_dataset(query_indices)
        return query_result, padding, query_indices

    def _get_cached_video_frames(
        self, ep_idx: int, query_video_indices: List[int]
    ) -> Dict:
        """Get video frames from the cache.

        Args:
            idx (int): Global frame index in the dataset.
            ep_idx (int): Actual episode index.
            ep_index_in_dataset (int): this is the #th episode loaded in the dataset,
                not the actual episode index.
        Returns:
            Dict: dicted of queriedvideo frames.
        """
        if self.video_backend == "cache_all" or self.video_backend == "cache_zarr":
            # query constructed cache with all video frames.
            video_frames = self.video_cache.query(ep_idx, query_video_indices)
        elif self.video_backend == "cache_current":
            # Blocking query - will update the cache dynamically so blocking may be needed.
            video_frames = self.video_cache.block_query(
                ep_idx, self.meta, query_video_indices
            )
        else:
            raise NotImplementedError(
                "Only 'all' and 'current' are supported for video caching."
            )
        return video_frames

    def __get_condition_check_item__(self, idx) -> Dict[str, Any]:
        """
        Get item for condition check. Returns only video frames and skill conditions.

        Args:
            idx: Global frame index in the dataset

        Returns:
            Dict containing:
                - Video frames for each video key
                - Initial condition for current skill
                - Terminal condition for current skill
        """
        hf_dataset_item = self.hf_dataset[idx]  # does not include video frames.
        item = {}

        # Get the current skill ID from the frame data
        skill_id = hf_dataset_item["skill_id"]

        # Get skill metadata to access conditions
        skill_metadata = self.meta.get_skill_metadata(skill_id)

        # Add initial and terminal conditions
        item["initial_condition"] = skill_metadata.get_initial_condition()
        item["terminal_condition"] = skill_metadata.get_terminal_conditions_set()

        # Get episode info for video frame access
        ep_idx = hf_dataset_item["episode_index"].item()
        ep_index_loaded = (
            self.episodes.index(ep_idx) if self.episodes is not None else ep_idx
        )

        # Get video frames if they exist
        if len(self.meta.video_keys) > 0:
            query_video_indices = self._get_video_query_indices(idx, ep_index_loaded)
            if self.cache_video_frames:
                video_frames = self._get_cached_video_frames(
                    ep_idx, query_video_indices
                )
            else:
                video_frames = self._get_video_frames(ep_idx, query_video_indices)

            # Add video frames to the returned dictionary
            item.update(video_frames)

            # We don't need normalization or transforms for condition checking
            # if self.normalize_images:
            #     video_frames = dict_apply(
            #         video_frames, lambda x: x.type(torch.float32) / 255.0
            #     )
            # if self.image_transforms:
            #     # Transform the images
            #     for cam in self.meta.camera_keys:
            #         item[cam] = self.image_transforms(item[cam])

        return item

    def __getitem__(self, idx) -> Dict[str, Any]:
        # threadpool_limits(1)
        hf_dataset_item = self.hf_dataset[idx]  # does not include video frames.
        if self.load_additional_info:
            # Includes more information for debugging.
            item = hf_dataset_item
        else:
            # Only includes essential features for training.
            item = {}
        ep_idx = hf_dataset_item["episode_index"].item()  # The real episode index.
        # query_indices = None
        ep_index_loaded = (
            self.episodes.index(ep_idx) if self.episodes is not None else ep_idx
        )
        if self.delta_indices is not None:
            # delta indices must be set if using multiple steps of observations.
            query_result, padding, _ = self._get_hf_dataset(
                idx, ep_index_loaded, ep_idx
            )
            if self.use_relative_action:
                for action_key, pose_key in self.action_relative_to_pose.items():
                    query_result[action_key] = self._get_relative_action(
                        parent_pose=query_result[pose_key][-1],
                        action=query_result[action_key],
                        action_rep=self.dataset_action_rep,
                        pose_rep=self.dataset_pose_rep,
                    )
            if self.load_additional_info:
                item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val
        if self.query_parquet_only:
            # Filter out unused fields that might cause variable length issues
            filtered_item = {}
            for key, value in item.items():
                # TODO: Remove the state field in simulator.
                if key != "states":  # Exclude states field as it's not used in training
                    filtered_item[key] = value
            return filtered_item
        if len(self.meta.video_keys) > 0:
            query_video_indices = self._get_video_query_indices(idx, ep_index_loaded)
            if self.cache_video_frames:
                video_frames = self._get_cached_video_frames(
                    ep_idx, query_video_indices
                )
            else:
                video_frames = self._get_video_frames(ep_idx, query_video_indices)
            if self.normalize_images:
                video_frames = dict_apply(
                    video_frames, lambda x: x.type(torch.float32) / 255.0
                )
            item = {**item, **video_frames}
            if self.image_transforms:
                # Transform the images.
                for cam in self.meta.camera_keys:
                    item[cam] = self.image_transforms(item[cam])
        if self.load_prompt:
            if self.load_additional_info:
                # Task id and skill ids are both loaded in item.
                task_idx = item.pop("task_index").item()
                skill_id = item.get("skill_id", None)
            else:
                # Need to grab the task index from the hf dataset.
                task_idx = hf_dataset_item["task_index"].item()
                skill_id = hf_dataset_item["skill_id"]

            if skill_id is not None and skill_id != "none":
                # for long horizon tasks, we use the skill description.
                item[PROMPT_PREFIX] = self.meta.get_skill_description(skill_id)
            else:
                item[PROMPT_PREFIX] = self.meta.get_task_description(task_idx)
            # # As an alternative, we can use the task description from episode metadata.
            # assert ep_idx == self.meta.episodes[ep_idx]["episode_index"]
            # task_description = self.meta.episodes[ep_idx]["tasks"][0]
            # item[PROMPT_PREFIX] = task_description
        if self.dataset_postprocess:
            item = self.dataset_postprocess(item)
        return item

    def _get_relative_action(
        self,
        parent_pose: torch.Tensor,
        action: torch.Tensor,
        action_rep: str,
        pose_rep: str,
    ) -> torch.Tensor:
        """
        Convert pose gripper action to relative action.
        """
        action_cls = PoseGripperAction.from_rep(action, from_rep=action_rep)
        pose_tf = Transform.from_rep(parent_pose, from_rep=pose_rep)
        action_cls.to_relative(pose_tf)
        return action_cls.to_rep(action_rep).astype(np.float32)

    def _get_self_dataloader(
        self, batch_size: int = 64, shuffle: bool = False, num_workers: int = 8
    ):
        return torch.utils.data.DataLoader(
            self, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
        )

    def _prepare_action_stats(
        self, sample_fps: float, action_horizon: int, n_obs_steps: int
    ):
        """
        Prepare action stats for action as action may be converted to relative action.
        """
        if self.use_relative_action:
            logging.info(colored("Using relative action.", "red", attrs=["bold"]))
        else:
            logging.info(colored("Using absolute action.", "green", attrs=["bold"]))
        if self.use_relative_action:
            relative_action_stats = self._get_rel_action_stats(
                sample_fps, action_horizon, n_obs_steps
            )
            for action_key in relative_action_stats:
                self.meta.stats[action_key] = relative_action_stats[action_key]
        # else:
        #     for action_key in self.meta.action_keys:
        #         self._get_abs_action_stats(action_key)

    @torch.no_grad()
    def _get_rel_action_stats(
        self, sample_fps: float, action_horizon: int, n_obs_steps: int
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare relative action stats, and substitute the existing stats if exists.
        """
        assert self.delta_timestamps is not None, (
            "Delta indices must be set to prepare relative action stats."
        )

        relative_action_stats = {}
        for action_key, pose_key in self.action_relative_to_pose.items():
            if (
                self.meta.action_stats is not None
                and action_key in self.meta.action_stats
            ):
                for action_stat_dict in self.meta.action_stats[action_key]:
                    if (
                        action_stat_dict["rep"] == self.dataset_action_rep
                        and action_stat_dict["relative_to"] == pose_key
                        and action_stat_dict["sample_fps"] == sample_fps
                        and action_stat_dict["action_horizon"] == action_horizon
                        and action_stat_dict["n_obs_steps"] == n_obs_steps
                    ):
                        relative_action_stats[action_key] = dict_apply(
                            action_stat_dict["stats"], lambda x: torch.tensor(x)
                        )
                        break
        missing_action_stats_keys = [
            action_key
            for action_key in self.meta.action_keys
            if action_key not in relative_action_stats
        ]
        if len(missing_action_stats_keys) == 0:
            return relative_action_stats
        logging.info(
            f"Preparing relative action stats for {missing_action_stats_keys}."
        )
        this_dataloader = self._get_self_dataloader(
            batch_size=256, shuffle=False, num_workers=16
        )
        relative_action_dict = dict([(key, []) for key in missing_action_stats_keys])
        # Disable video frame loading.
        self.query_parquet_only = True

        for batch in tqdm(this_dataloader):
            # (B*T, action_dim)
            for action_key in missing_action_stats_keys:
                batch_action = batch[action_key].flatten(start_dim=0, end_dim=-2)
                relative_action_dict[action_key].append(batch_action)
        self.query_parquet_only = False

        for action_key in missing_action_stats_keys:
            # (n_frame*T, action_dim) in relative frame.
            all_rel_actions = torch.cat(relative_action_dict[action_key], dim=0)
            # Generate stats.
            stats = array_to_stats(all_rel_actions)
            logging.info(f"stats for {action_key}: {stats}")
            relative_action_stats[action_key] = stats
            this_stats_meta = {
                "rep": self.dataset_action_rep,
                "relative_to": self.action_relative_to_pose[action_key],
                "sample_fps": int(sample_fps),
                "action_horizon": int(action_horizon),
                "n_obs_steps": int(n_obs_steps),
                "stats": serialize_dict(stats),
            }
            if self.meta.action_stats is None:
                self.meta.action_stats = {}
            if action_key not in self.meta.action_stats:
                self.meta.action_stats[action_key] = []
            self.meta.action_stats[action_key].append(this_stats_meta)
        write_json(self.meta.action_stats, self.root / ACTION_STATS_PATH)
        return relative_action_stats

    def __len__(self):
        return self.num_frames

    def __repr__(self):
        feature_keys = list(self.features)
        return (
            f"{self.__class__.__name__}({{\n"
            f"    Repository ID: '{self.repo_id}',\n"
            f"    Number of selected episodes: '{self.num_episodes}',\n"
            f"    Number of selected samples: '{self.num_frames}',\n"
            f"    Features: '{feature_keys}',\n"
            "})',\n"
        )

    def _get_image_file_path(
        self, episode_index: int, image_key: str, frame_index: int
    ) -> Path:
        # FOR DATA COLLECTION.
        fpath = DEFAULT_IMAGE_PATH.format(
            image_key=image_key, episode_index=episode_index, frame_index=frame_index
        )
        return self.root / fpath

    def encode_videos(self) -> None:
        """
        Use ffmpeg to convert frames stored as png into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        for ep_idx in range(self.meta.total_episodes):
            self.encode_episode_videos(ep_idx)

    def encode_episode_videos(self, episode_index: int) -> Dict:
        """
        Use ffmpeg to convert frames stored as png into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        video_paths = {}
        for key in self.meta.video_keys:
            video_path = self.root / self.meta.get_video_file_path(episode_index, key)
            video_paths[key] = str(video_path)
            if video_path.is_file():
                # Skip if video is already encoded. Could be the case when resuming data recording.
                continue
            img_dir = self._get_image_file_path(
                episode_index=episode_index, image_key=key, frame_index=0
            ).parent
            encode_video_frames_cv2(img_dir, video_path, self.fps, overwrite=True)
        return video_paths

    def consolidate(
        self, run_compute_stats: bool = True, keep_image_files: bool = False
    ) -> None:
        """
        Consolidate the dataset by loading the hf_dataset, checking the timestamps,
        encoding videos, and removing image files if requested.
        """
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )
        check_timestamps_sync(
            self.hf_dataset, self.episode_data_index, self.fps, self.tolerance_s
        )

        if len(self.meta.video_keys) > 0:
            self.encode_videos()
            self.meta.write_video_info()

            if not keep_image_files:
                # This is moved here as video must be used and
                # exist before removing the image files.
                img_dir = self.root / "images"
                if img_dir.is_dir():
                    shutil.rmtree(self.root / "images")

        video_files = list(self.root.rglob("*.mp4"))
        assert len(video_files) == self.meta.total_episodes * len(
            self.meta.video_keys
        ), (
            f"Expected {self.meta.total_episodes * len(self.meta.video_keys)} video files, but got {len(video_files)}"
        )

        parquet_files = list(self.root.rglob("*.parquet"))
        assert len(parquet_files) == self.meta.total_episodes, (
            f"Expected {self.meta.total_episodes} parquet files, but got {len(parquet_files)}"
        )

        if run_compute_stats:
            self._compute_stats(parquet_files)
            self.consolidated = True
        else:
            logging.warning(
                "Skipping computation of the dataset statistics, dataset is not fully consolidated."
            )

    def _compute_stats(self, parquet_files: List[Path] | None = None):
        if parquet_files is None:
            parquet_files = list(self.root.rglob("*.parquet"))
        self.meta.stats = calculate_dataset_statistics(
            parquet_files, self.meta.video_keys
        )
        serialized_stats = serialize_dict(self.meta.stats)
        write_json(serialized_stats, self.root / STATS_PATH)


class LeRobotMultiDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        roots: str | Path | None = None,
        episodes: Dict[str, List[int] | str | None] | None = None,
        image_augmentation: ImageTransforms | None = None,
        dataset_postprocess: Callable | None = None,
        n_obs_steps: int | None = 1,
        action_horizon: int | None = 1,
        sample_fps: float | None = None,
        use_relative_action: bool = False,
        action_relative_to_pose: Dict[str, str] | None = None,
        load_additional_info: bool = True,
        load_prompt: bool = True,
        # load_action_keys: List[str] | None = None,  # TODO: Remove this.
        video_backend: str | None = "decord",
        cache_frame_size: tuple[int, int] | None = None,
        cache_video_workers: int | None = None,
        validity_labels_filter: List[str] = [
            "smooth",
            "corrected",
        ],  # This will be episode level filter.
        normalize_images: bool = True,  # Whether to normalize the images from 0-255 to 0-1.
        long_horizon_training: bool = True,  # Using the skill metadata for training.

        disable_uncommon_features: bool = False,  # TODO(policy): experimental design of handling missing features.

        dataset_sampling_weights: List[float] | None = None,
        balance_dataset_weights: bool = False,
    ):
        """
        TODO: 
        1. Handling of merged stats - need a quicker way of checking.
        2. Handling of missing features - determine the keys to fill for each dataset.
        3. Handling of different action representations - need to convert to the same representation.
        4. Dataset sanity check for each of the datasets in the list.
        5. Frame rate checking.
        """
        super().__init__()
        self.roots = roots

        self.disable_uncommon_features = disable_uncommon_features
        # Make the datasets.
        self._datasets: List[LeRobotSingleDataset] = []
        self._dataset_lengths: List[int] = []

        for root in roots:
            self._datasets.append(
                LeRobotSingleDataset(
                    repo_id="dataset/test",
                    root=root,
                    episodes=episodes if not episodes else episodes[root],
                    image_augmentation=image_augmentation,
                    dataset_postprocess=dataset_postprocess,
                    n_obs_steps=n_obs_steps,
                    action_horizon=action_horizon,
                    sample_fps=sample_fps,
                    use_relative_action=use_relative_action,
                    action_relative_to_pose=action_relative_to_pose,
                    load_additional_info=load_additional_info,
                    load_prompt=load_prompt,
                    video_backend=video_backend,
                    cache_frame_size=cache_frame_size,
                    cache_video_workers=cache_video_workers,
                    validity_labels_filter=validity_labels_filter,
                    normalize_images=normalize_images,
                    long_horizon_training=long_horizon_training,
                    tolerant_missing_features=not disable_uncommon_features,
                )
            )
            self._dataset_lengths.append(len(self._datasets[-1]))
        self._check_dataset_feature_alignment()∏

        # Sample a certain percentage of the each of the datasets during training.
        self._dataset_lengths = np.array([len(dataset) for dataset in self._datasets])
        if self.dataset_sampling_weights is not None:
            assert len(roots) == len(dataset_sampling_weights), \
                "The number of datasets and the number of sampling weights must be the same."
            if balance_dataset_weights:
                self.dataset_sampling_weights = []
        self.dataset_sampling_weights = dataset_sampling_weights


    def _check_dataset_feature_alignment(self):
        """
        Check the feature alignment of the datasets.

        We assert that the shapes should must be the same for all the datasets that share the same feature.
        We also check for missing keys.
        """
        from collections import defaultdict

        all_keys = set()
        for dataset in self._datasets:
            all_keys.update(dataset.features.keys())

        # Collect shapes and dtypes
        feature_shapes = defaultdict(dict)
        feature_dtypes = defaultdict(dict)
        for dataset_index, dataset in enumerate(self._datasets):
            for feat, meta in dataset.features.items():
                feature_shapes[feat][dataset_index] = meta.get("shape")
                feature_dtypes[feat][dataset_index] = meta.get("dtype")

        # Check for shape mismatches
        shape_mismatches = {}
        for feat, dataset_shapes in feature_shapes.items():
            shapes = set(dataset_shapes.values())
            if len(shapes) > 1:
                shape_mismatches[feat] = dataset_shapes

        assert len(shape_mismatches) == 0,\
            f"Shape mismatch found in datasets: {shape_mismatches}."

        # Missing key report
        self.missing_keys = {}
        for dataset_index, dataset in enumerate(self._datasets):
            present_keys = set(dataset.features.keys())
            missing = all_keys - present_keys
            missing_info = {}

            for key in missing:
                ref_shape = next(iter(feature_shapes[key].values()))
                ref_dtype = next(iter(feature_dtypes[key].values()))
                missing_info[key] = {
                    "shape": ref_shape,
                    "dtype": ref_dtype
                }
            if len(missing_info) > 0:
                self.missing_keys[dataset_index] = missing_info

        if len(self.missing_keys) > 0:
            logging.warning(f"Missing keys found in datasets: {self.missing_keys}.")
            if not self.disable_uncommon_features:
                logging.warning("Will fill null values for the missing keys.")
            else:
                logging.warning("Disabling uncommon features.")

    def __len__(self):
        return self.num_frames

    @property
    def num_datasets(self) -> int:
        return len(self._datasets)

    @cached_property
    def num_frames(self) -> int:
        return sum(d.num_frames for d in self._datasets)

    @cached_property
    def num_episodes(self) -> int:
        return sum(d.num_episodes for d in self._datasets)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ...

    def __repr__(self):
        return f"""{self.__class__.__name__}(
            datasets={self.roots},
            num_datasets={self.num_datasets},
            num_frames={self.num_frames},
            num_episodes={self.num_episodes},
        )"""

    @staticmethod
    def compute_overall_statistics(
        per_task_stats: list[dict[str, dict[str, list[float] | np.ndarray]]],
        dataset_sampling_weights: list[float] | np.ndarray,
        percentile_mixing_method: str = "weighted_average",
    ) -> dict[str, dict[str, list[float]]]:
        """
        Computes overall statistics from per-task statistics using dataset sample weights.

        Args:
            per_task_stats: List of per-task statistics.
            Example format of one element in the per-task statistics list:
                {
                    "state.gripper": {
                        "min": [...],
                        "max": [...],
                        "mean": [...],
                        "std": [...],
                        "q01": [...],
                        "q99": [...],
                    },
                    ...
                }
            dataset_sampling_weights: List of sample weights for each task.
            percentile_mixing_method: The method to mix the percentiles, either "weighted_average" or "weighted_std".

        Returns:
            A dict of overall statistics per modality.
        """
        # Normalize the sample weights to sum to 1
        dataset_sampling_weights = np.array(dataset_sampling_weights)
        normalized_weights = dataset_sampling_weights / dataset_sampling_weights.sum()

        # Initialize overall statistics dict
        overall_stats: dict[str, dict[str, list[float]]] = {}

        # Get the list of modality keys
        modality_keys = per_task_stats[0].keys()

        for modality in modality_keys:
            # Number of dimensions (assuming consistent across tasks)
            num_dims = len(per_task_stats[0][modality]["mean"])

            # Initialize accumulators for means and variances
            weighted_means = np.zeros(num_dims)
            weighted_squares = np.zeros(num_dims)

            # Collect min, max, q01, q99 from all tasks
            min_list = []
            max_list = []
            q01_list = []
            q99_list = []

            for task_idx, task_stats in enumerate(per_task_stats):
                w_i = normalized_weights[task_idx]
                stats = task_stats[modality]
                means = np.array(stats["mean"])
                stds = np.array(stats["std"])

                # Update weighted sums for mean and variance
                weighted_means += w_i * means
                weighted_squares += w_i * (stds**2 + means**2)

                # Collect min, max, q01, q99
                min_list.append(stats["min"])
                max_list.append(stats["max"])
                q01_list.append(stats["q01"])
                q99_list.append(stats["q99"])

            # Compute overall mean
            overall_mean = weighted_means.tolist()

            # Compute overall variance and std deviation
            overall_variance = weighted_squares - weighted_means**2
            overall_std = np.sqrt(overall_variance).tolist()

            # Compute overall min and max per dimension
            overall_min = np.min(np.array(min_list), axis=0).tolist()
            overall_max = np.max(np.array(max_list), axis=0).tolist()

            # Compute overall q01 and q99 per dimension
            # Use weighted average of per-task quantiles
            q01_array = np.array(q01_list)
            q99_array = np.array(q99_list)
            if percentile_mixing_method == "weighted_average":
                weighted_q01 = np.average(q01_array, axis=0, weights=normalized_weights).tolist()
                weighted_q99 = np.average(q99_array, axis=0, weights=normalized_weights).tolist()
                # std_q01 = np.std(q01_array, axis=0).tolist()
                # std_q99 = np.std(q99_array, axis=0).tolist()
                # print(modality)
                # print(f"{std_q01=}, {std_q99=}")
                # print(f"{weighted_q01=}, {weighted_q99=}")
            elif percentile_mixing_method == "min_max":
                weighted_q01 = np.min(q01_array, axis=0).tolist()
                weighted_q99 = np.max(q99_array, axis=0).tolist()
            else:
                raise ValueError(f"Invalid percentile mixing method: {percentile_mixing_method}")

            # Store the overall statistics for the modality
            overall_stats[modality] = {
                "min": overall_min,
                "max": overall_max,
                "mean": overall_mean,
                "std": overall_std,
                "q01": weighted_q01,
                "q99": weighted_q99,
            }

        return overall_stats


# # TODO: Adapt this to our needs.
# class MultiLeRobotDataset(torch.utils.data.Dataset):
#     """A dataset consisting of multiple underlying `LeRobotDataset`s.

#     The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
#     structure of `LeRobotDataset`.
#     """
#     # TODO(dataset): Add docstring
#     def __init__(
#         self,
#         repo_ids: List[str],
#         root: str | Path | None = None,
#         episodes: Dict | None = None,
#         image_transforms: Callable | None = None,
#         delta_timestamps: Dictlist[float]] | None = None,
#         tolerances_s: Dict | None = None,
#         download_videos: bool = True,
#         local_files_only: bool = False,
#         video_backend: str | None = None,
#     ):
#         super().__init__()
#         self.repo_ids = repo_ids
#         self.root = Path(root) if root else LEROBOT_HOME
#         self.tolerances_s = tolerances_s if tolerances_s else {repo_id: 1e-4 for repo_id in repo_ids}
#         # Construct the underlying datasets passing everything but `transform` and `delta_timestamps` which
#         # are handled by this class.
#         self._datasets = [
#             LeRobotDataset(
#                 repo_id,
#                 root=self.root / repo_id,
#                 episodes=episodes[repo_id] if episodes else None,
#                 image_transforms=image_transforms,
#                 delta_timestamps=delta_timestamps,
#                 tolerance_s=self.tolerances_s[repo_id],
#                 download_videos=download_videos,
#                 local_files_only=local_files_only,
#                 video_backend=video_backend,
#             )
#             for repo_id in repo_ids
#         ]

#         # Disable any data keys that are not common across all of the datasets. Note: we may relax this
#         # restriction in future iterations of this class. For now, this is necessary at least for being able
#         # to use PyTorch's default DataLoader collate function.
#         self.disabled_features = set()
#         intersection_features = set(self._datasets[0].features)
#         for ds in self._datasets:
#             intersection_features.intersection_update(ds.features)
#         if len(intersection_features) == 0:
#             raise RuntimeError(
#                 "Multiple datasets were provided but they had no keys common to all of them. "
#                 "The multi-dataset functionality currently only keeps common keys."
#             )
#         for repo_id, ds in zip(self.repo_ids, self._datasets, strict=True):
#             extra_keys = set(ds.features).difference(intersection_features)
#             logging.warning(
#                 f"keys {extra_keys} of {repo_id} were disabled as they are not contained in all the "
#                 "other datasets."
#             )
#             self.disabled_features.update(extra_keys)

#         self.image_transforms = image_transforms
#         self.delta_timestamps = delta_timestamps
#         self.stats = aggregate_stats(self._datasets)

#     @property
#     def repo_id_to_index(self):
#         """Return a mapping from dataset repo_id to a dataset index automatically created by this class.

#         This index is incorporated as a data key in the dictionary returned by `__getitem__`.
#         """
#         return {repo_id: i for i, repo_id in enumerate(self.repo_ids)}

#     @property
#     def repo_index_to_id(self):
#         """Return the inverse mapping if repo_id_to_index."""
#         return {v: k for k, v in self.repo_id_to_index}

#     @property
#     def fps(self) -> int:
#         """Frames per second used during data collection.

#         NOTE: Fow now, this relies on a check in __init__ to make sure all sub-datasets have the same info.
#         """
#         return self._datasets[0].meta.info["fps"]

#     @property
#     def video(self) -> bool:
#         """Returns True if this dataset loads video frames from mp4 files.

#         Returns False if it only loads images from png files.

#         NOTE: Fow now, this relies on a check in __init__ to make sure all sub-datasets have the same info.
#         """
#         return self._datasets[0].meta.info.get("video", False)

#     @property
#     def features(self) -> datasets.Features:
#         features = {}
#         for dataset in self._datasets:
#             features.update({k: v for k, v in dataset.hf_features.items() if k not in self.disabled_features})
#         return features

#     @property
#     def camera_keys(self) -> List[str]:
#         """Keys to access image and video stream from cameras."""
#         keys = []
#         for key, feats in self.features.items():
#             if isinstance(feats, (datasets.Image, VideoFrame)):
#                 keys.append(key)
#         return keys

#     @property
#     def video_frame_keys(self) -> List[str]:
#         """Keys to access video frames that requires to be decoded into images.

#         Note: It is empty if the dataset contains images only,
#         or equal to `self.cameras` if the dataset contains videos only,
#         or can even be a subset of `self.cameras` in a case of a mixed image/video dataset.
#         """
#         video_frame_keys = []
#         for key, feats in self.features.items():
#             if isinstance(feats, VideoFrame):
#                 video_frame_keys.append(key)
#         return video_frame_keys

#     @property
#     def num_frames(self) -> int:
#         """Number of samples/frames."""
#         return sum(d.num_frames for d in self._datasets)

#     @property
#     def num_episodes(self) -> int:
#         """Number of episodes."""
#         return sum(d.num_episodes for d in self._datasets)

#     @property
#     def tolerance_s(self) -> float:
#         """Tolerance in seconds used to discard loaded frames when their timestamps
#         are not close enough from the requested frames. It is only used when `delta_timestamps`
#         is provided or when loading video frames from mp4 files.
#         """
#         # 1e-4 to account for possible numerical error
#         return 1 / self.fps - 1e-4

#     def __len__(self):
#         return self.num_frames

#     def __getitem__(self, idx: int) -> Dictstr, torch.Tensor]:
#         if idx >= len(self):
#             raise IndexError(f"Index {idx} out of bounds.")
#         # Determine which dataset to get an item from based on the index.
#         start_idx = 0
#         dataset_idx = 0
#         for dataset in self._datasets:
#             if idx >= start_idx + dataset.num_frames:
#                 start_idx += dataset.num_frames
#                 dataset_idx += 1
#                 continue
#             break
#         else:
#             raise AssertionError("We expect the loop to break out as long as the index is within bounds.")
#         item = self._datasets[dataset_idx][idx - start_idx]
#         item["dataset_index"] = torch.tensor(dataset_idx)
#         for data_key in self.disabled_features:
#             if data_key in item:
#                 del item[data_key]

#         return item

#     def __repr__(self):
#         return (
#             f"{self.__class__.__name__}(\n"
#             f"  Repository IDs: '{self.repo_ids}',\n"
#             f"  Number of Samples: {self.num_frames},\n"
#             f"  Number of Episodes: {self.num_episodes},\n"
#             f"  Type: {'video (.mp4)' if self.video else 'image (.png)'},\n"
#             f"  Recorded Frames per Second: {self.fps},\n"
#             f"  Camera Keys: {self.camera_keys},\n"
#             f"  Video Frame Keys: {self.video_frame_keys if self.video else 'N/A'},\n"
#             f"  Transformations: {self.image_transforms},\n"
#             f")"
#         )
