"""
Author: Adapted from LeRobotDataset
Date: 2025-01-14 15:47:06
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-19 18:43:50
FilePath: /code/policy_learning_pipline/robot_learning/dataset/lerobot_dataset.py
Description:
1. Lerobot dataset with training features - relative action, etc.
"""

import logging
import os
import shutil
from pathlib import Path
from typing import Callable
import datasets
import numpy as np
import PIL.Image
import torch
import torch.utils
from datasets import load_dataset
from tqdm import tqdm

# For huggingface format compatibility
from huggingface_hub import create_repo, snapshot_download, upload_folder

from robot_learning.dataset.base_dataset import BaseDataset
from robot_learning.utils.pytorch_util import dict_apply
from robot_learning.dataset.lerobot_utils.compute_stats import (
    aggregate_stats,
    compute_stats,
)
from robot_learning.dataset.lerobot_utils.image_writer import (
    AsyncImageWriter,
    write_image,
)
from robot_learning.dataset.lerobot_utils.utils import (
    DEFAULT_IMAGE_PATH,
    INFO_PATH,
    STATS_PATH,
    check_delta_timestamps,
    check_timestamps_sync,
    check_version_compatibility,
    create_branch,
    create_lerobot_dataset_card,
    get_delta_indices,
    get_episode_global_index,
    get_hf_features_from_features,
    hf_transform_to_torch,
    serialize_dict,
    write_json,
    write_parquet,
    prepare_timestamps,
)
from robot_learning.dataset.lerobot_utils.video_utils import (
    VideoFrame,
    decode_video_frames_torchvision,
    decode_video_frames_torchcodec,
    decode_video_frames_decord,
    encode_video_frames_cv2,
)
from robot_learning.dataset.lerobot_utils.video_cache import (
    VideoSharedCache,
    VideoCache,
    VideoFileCache,
)

from robot_learning.common.transform_util import Transform
from robot_learning.common.action_util import PoseGripperAction
from robot_learning.policy.common.normalize_util import array_to_stats, NORMALIZER_FACTORY
from robot_learning.policy.common.normalizer import LinearNormalizer
from robot_learning.dataset.common.lerobot_dataset_meta import LeRobotDatasetMetadata
import torchvision.transforms.v2
from robot_learning.common.constants import (
    ACTION_REL_KEY_IN_STATS,
    OBS_IMAGE_PREFIX,
    OBS_STATE_PREFIX,
    ACTION_PREFIX,
    OBS_PREFIX,
    # TASK_STATUS_LABELS,
    ACTION,
    OBS_NORMALIZER_KEY_PREFIX,
    ACTION_NORMALIZER_KEY_PREFIX,
)

# This is only used for getting the robot type and features from the robot.
# from lerobot.common.robot_devices.robots.utils import Robot  # TODO(dataset): Get rid of this import


# For maintainers, see lerobot/common/datasets/push_dataset_to_hub/CODEBASE_VERSION.md
CODEBASE_VERSION = "v2.0"
LEROBOT_HOME = Path(
    os.getenv("LEROBOT_HOME", "~/.cache/huggingface/lerobot")
).expanduser()


class LeRobotDataset(BaseDataset):
    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: list[int] | str | None = None,
        load_shape_meta: dict[str, dict] | None = None,
        # Added: label filter, load only episodes with certain labels.
        load_labels: list[str] | None = None,
        image_transforms=None,
        # Added: prepare the delta_timestamps for sampling.
        obs_step: int = 1,
        action_horizon: int = 1,
        sample_fps: float = None,
        tolerance_s: float = 1e-4,
        # Added: cache video frames to speed up sampling.
        cache_video_frames: (
            str | None
        ) = None,  # cache 'all' at once or 'current' on the fly or None.
        cache_frame_size: tuple[int, int] | None = None,
        cache_video_workers: int = 1,  # TODO: This can only be 1 on H100.
        # Added: abs_action to set abs or rel action.
        action_relative_to_pose: list[str] | None = None,  # Added this parameter
        # Added: whether to return more information in sampled dict.
        debug_sampling: bool = True,
        video_backend: str | None = None,
        # TODO: we don't need this lerobot stuff.
        local_files_only: bool = True,
        download_videos: bool = False,
        composed_action_output: bool = True,  # Will be deprecated.
    ):
        """
        # LeRobotDataset

        A dataset class adapted from LeRobotDataset for handling robot data collection and training.

        ## Key Features

        - Video frame caching for improved sampling performance
        - Support for both absolute and relative action representations
        - Flexible episode filtering based on labels
        - Configurable image transformations
        - Timestamp synchronization checking

        ## Parameters

        ### Required
        - `repo_id` (str): Repository identifier for dataset storage. This is a feature for HF and not relevant to our task.

        ### Optional
        - `root` (Path | str | None): Local directory for data storage. Defaults to `~/.cache/huggingface/lerobot`. Can be overridden via `LEROBOT_HOME` environment variable.

        - `episodes` (list[int] | None): Specific episode indices to load. If None, loads all episodes.

        - `load_labels` (list[str] | None): Filter episodes by specific labels (e.g., ["success", "recovered"]).

        - `image_transforms` (Callable | None): Apply torchvision.transforms.v2 transformations to visual data (both videos and images).

        - `obs_step` (int): Observation step size. Defaults to 1.

        - `action_horizon` (int): Number of future actions to consider. Defaults to 1.

        - `sample_fps` (float | None): Sampling frequency for timestamps.

        - `tolerance_s` (float): Timestamp synchronization tolerance in seconds. Ensures timestamps are separated by 1/fps ± tolerance. Defaults to 1e-4.

        ### Video Caching Options
        - `cache_video_frames` (str | None): Video frame caching strategy:
        - "all": Cache all frames at initialization
        - "current": Cache frames dynamically during training
        - None: No caching, degrade to lerobot's default video loader with slow sampling speed.

        - `cache_frame_size` (tuple[int, int] | None): Target size for cached frames
        - `cache_video_workers` (int): Number of workers for video caching. Currently limited to 1 on H100.

        ### Action Configuration
        - `action_relative_to_pose` (list[str] | None): Specify pose keys for relative action computation. None means absolute actions (typically in base frame).

        ### Debug Options
        - `debug_sampling` (bool): Include additional sampling information in returned dictionaries. Defaults to True.

        ### Legacy Parameters (To be removed)
        - `local_files_only` (bool): Use local files only. Should always be True.
        - `download_videos` (bool): Download videos from Hugging Face. Not used.
        """
        super().__init__()
        self.repo_id = repo_id
        self.root = Path(root)
        # Add action_relative_to_pose as class attribute early
        self.action_relative_to_pose = action_relative_to_pose

        # ============================== Prepare Image transforms. ==============================
        if image_transforms is not None and not isinstance(
            image_transforms[0], torch.nn.Module
        ):
            assert image_transforms[0].type == "RandomCrop"
            ratio = image_transforms[0].ratio
            image_shape = image_transforms[0].image_shape  # [channel, height, width]
            resize = image_transforms[0].resize
            crop_square = image_transforms[0].crop_square
            randon_crop_image_transforms = []
            image_raw_shape = (
                cache_frame_size  # TODO: Currently using the cache frame size.
            )
            if crop_square:
                width = min(cache_frame_size[0], cache_frame_size[1])
                image_raw_shape = [width, width]  # [h, w]
                # Currently we crop the center of the image to make it square.
                randon_crop_image_transforms.append(
                    torchvision.transforms.v2.CenterCrop(size=width)
                )
            if ratio < 1.0:
                # Do random crop.
                randon_crop_image_transforms.append(
                    torchvision.transforms.v2.RandomCrop(
                        size=(
                            int(image_raw_shape[0] * ratio),
                            int(image_raw_shape[1] * ratio),
                        )
                    )
                )
            if resize:
                # Resize to target training shape.
                randon_crop_image_transforms.append(
                    torchvision.transforms.v2.Resize(
                        size=tuple(image_shape[1:]), antialias=True
                    )
                )
            # Must-have random crop and resize, and customizable transforms
            image_transforms = randon_crop_image_transforms + image_transforms[1:]
        image_transforms = (
            None
            if image_transforms is None
            else torchvision.transforms.v2.Compose(image_transforms)
        )
        self.image_transforms = image_transforms
        # self.image_transforms_mask = torchvision.transforms.v2.Compose(randon_crop_image_transforms)

        self.tolerance_s = tolerance_s
        self.video_backend = video_backend if video_backend else "pyav"
        self.delta_indices = None
        self.local_files_only = local_files_only

        # => Added: debug_sampling to return more information in sampled dict.
        self.debug_sampling = debug_sampling

        # Used during data recording. Important to initialize it to enable
        # async image writing; otherwise huge lag will be introduced.
        self.image_writer = None
        self.episode_buffer = None

        self.root.mkdir(exist_ok=True, parents=True)

        # ============================== Load metadata ==============================
        self.meta = LeRobotDatasetMetadata(
            self.repo_id, self.root, self.local_files_only
        )

        # ============================== Prepare Shape meta for training. ==============================
        self.action_conversions = {}
        self.pose_conversions = {}
        if load_shape_meta is not None:
            load_shape_meta = dict(load_shape_meta)
            # Check if load_shape_meta is compatible with meta.
            # Now we use this to check if the action rep or pose rep need conversion.
            load_state_keys = []
            load_pose_keys = []
            load_video_keys = []
            load_image_keys = []
            for key, value in load_shape_meta.items():
                if key.startswith(OBS_STATE_PREFIX):
                    if key not in self.meta.state_keys:
                        raise ValueError(f"Key not in meta: {key}")
                    load_state_keys.append(key)
                    # If rep is specified for training and 
                    # it is different from the meta rep, we need to convert the action.
                    if "pose" in key and "rep" in value and value["rep"] != self.meta.features[key]["rep"]:
                        self.pose_conversions[key] = {
                            "from_rep": self.meta.features[key]["rep"],
                            "to_rep": value["rep"],
                            **value,  # Append other rep specific params.
                        }  # Can be directly passed to the convert function.
                        load_pose_keys.append(key)
                elif key.startswith(OBS_IMAGE_PREFIX):
                    if key not in self.meta.camera_keys:
                        raise ValueError(f"Key not in meta: {key}")
                    if self.meta.features[key]["dtype"] == "video":
                        load_video_keys.append(key)
                    elif self.meta.features[key]["dtype"] == "image":
                        load_image_keys.append(key)
                    else:
                        raise ValueError(
                            f"Unsupported dtype: {self.meta.features[key]['dtype']}"
                        )
                elif key.startswith(ACTION_PREFIX):
                    continue
                else:
                    raise ValueError(f"Unsupported key: {key}")
            # In train meta, There is only one action key "action".
            # Here we will check all the aciton keys from the meta and do the conversion if necessary.
            # What's more, all the keys will be concatenated into one "action" key.
            # The concatenation order must be specified in action_compose.
            load_action_repr = load_shape_meta[ACTION]["rep"]
            action_compose = load_shape_meta[ACTION].get("compose", None)
            if len(self.meta.action_keys) > 0:
                assert (
                    action_compose is not None
                ), "action_compose must be provided when there are multiple action keys."
            load_action_keys = (
                self.meta.action_keys if action_compose is None else action_compose
            )
            action_relative_to_pose = load_shape_meta[ACTION].get(
                "relative_to_pose", None
            )
            for action_key in load_action_keys:
                if action_key not in self.meta.features:
                    raise ValueError(f"Action key not in meta: {action_key}")
                if "rep" not in self.meta.features[action_key]:
                    print(f"[WARNING] Action key {action_key} has no rep.")
                    continue
                if load_action_repr != self.meta.features[action_key]["rep"]:
                    value = load_shape_meta[action_key]
                    self.action_conversions[action_key] = {
                        "from_rep": self.meta.features[action_key]["rep"],
                        "to_rep": load_action_repr,
                        **value,  # Append other rep specific params.
                    }  # Can be directly passed to the convert function.
            # Record the keys used for training:
            self.load_state_keys = load_state_keys  # Used in _query_hf_dataset
            self.load_action_keys = load_action_keys
            self.load_video_keys = load_video_keys
            self.load_image_keys = load_image_keys
            self.load_camera_keys = load_video_keys + load_image_keys
            self.load_feature_keys = \
                load_state_keys + self.load_action_keys + self.load_camera_keys
            # Assume all pose and all action have the same rep during training.
            # TODO(siyuan): Refactor this: Add pose_rep.action and pose_rep.pose to training config. (Refer to UMI.)
            self.load_action_repr = load_action_repr
            if len(load_pose_keys) > 0:
                self.load_pose_repr = load_shape_meta[load_pose_keys[0]]["rep"]
            else:
                if action_relative_to_pose is not None:
                    load_pose_keys = action_relative_to_pose
                    # Need to load additional keys for relative action.
                    self.load_state_keys.extend(load_pose_keys)
                    self.load_pose_repr = self.meta.features[load_pose_keys[0]]["rep"]
                else:
                    self.load_pose_repr = None
        else:
            # No override, use dataset meta to determine training keys.
            self.load_state_keys = self.meta.state_keys
            self.load_action_keys = self.meta.action_keys
            self.load_video_keys = self.meta.video_keys
            self.load_image_keys = self.meta.image_keys
            self.load_camera_keys = self.meta.camera_keys
            self.load_feature_keys = (
                self.load_state_keys + self.load_action_keys + self.load_camera_keys
            )
            self.load_action_repr = self.meta.features[self.load_action_keys[0]]["rep"]
            if len(self.load_state_keys) > 0:
                self.load_pose_repr = self.meta.features[self.load_state_keys[0]]["rep"]
            else:
                self.load_pose_repr = None
        # __getitem__ behavior control.
        # If True, the action will be composed to on constant.ACTION key in the __getitem__ method.
        self.composed_action_output = composed_action_output
        # If True, the video frame will not be loaded in the __getitem__ method.
        self.skip_video_frame_query = False
        # Prepare action_relative_to_pose in the order of load_action_keys.
        if action_relative_to_pose is not None:
            # Make sure action_relative_to_pose is a list.
            self.action_relative_to_pose = (
                [action_relative_to_pose]
                if isinstance(action_relative_to_pose, str)
                else action_relative_to_pose
            )
            # Make sure the length is the same.
            assert len(self.load_action_keys) == len(
                self.action_relative_to_pose
            ), f"action_relative_to_pose must be the same length as load_action_keys.\
                    load_action_keys: {self.load_action_keys}, action_relative_to_pose: {self.action_relative_to_pose}."
        else:
            self.action_relative_to_pose = None
        print(
            f"[LeRobotDataset] Training state keys: {self.load_state_keys}, action: {self.load_action_keys}, image: {self.load_camera_keys}."
        )
        print(
            f"[LeRobotDataset] Train action repr: {self.load_action_repr}. Train Pose repr: {self.load_pose_repr}."
        )
        print(
            f"[LeRobotDataset] Actions to convert: {self.action_conversions}, poses to convert: {self.pose_conversions}."
        )

        # ============================== Check version ==============================
        check_version_compatibility(self.repo_id, self.meta._version, CODEBASE_VERSION)

        # ============================== Prepare episodes to load ==============================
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
            self.episodes = episode_indices[slices].tolist()
        else:
            self.episodes = episodes

        if load_labels is not None:
            task_status_labels = self.meta.get_task_labels()
            filtered_episodes = []
            for label in load_labels:
                filtered_episodes.extend(task_status_labels[label])
            if self.episodes is None:
                self.episodes = filtered_episodes
            else:
                self.episodes = [
                    episode for episode in self.episodes if episode in filtered_episodes
                ]
            self.episodes.sort()

        # Now we can safely print episode info
        print(
            f"[LeRobotDataset] Training episodes: {len(self.episodes) if self.episodes is not None else 'all'}"
        )

        # Load actual data
        if not self.local_files_only:
            self.download_episodes(download_videos)
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_global_index(
            self.meta.episodes, self.episodes
        )

        # Check timestamps
        check_timestamps_sync(
            self.hf_dataset, self.episode_data_index, self.fps, self.tolerance_s
        )

        # ============================== Setup delta_indices ==============================
        if sample_fps is not None:
            # assert action_horizon is not None, "action_horizon must be provided when sample_fps is provided."
            self.delta_timestamps = prepare_timestamps(
                sample_fps, action_horizon, obs_step
            )
            check_delta_timestamps(self.delta_timestamps, self.fps, self.tolerance_s)
            self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)
            print(f"[LeRobotDataset] delta_indices: {self.delta_indices}")

        # ============================== Cache video frames ==============================
        self.cache_video_frames = cache_video_frames
        self.cache_video_workers = cache_video_workers
        self.cache_frame_size = cache_frame_size
        # Available stats implies all videos have been encoded and dataset is iterable
        self.consolidated = self.meta.stats is not None
        self.stats_compute_query = False

    def cache_video(self):
        """
        Lerobot's way of querying video frames is demanding for CPU performance.
        On server, we cache the video frames in memory or on disk to speed up sampling.
        """
        if len(self.load_video_keys) > 0:
            self.video_cache = None
            if self.cache_video_frames == "current":
                print(
                    f"[LeRobotDataset] Use dynamic cache for video frames: {self.load_video_keys}."
                )
                self.video_cache = VideoSharedCache(size=tuple(self.cache_frame_size))
            elif self.cache_video_frames == "all":
                self.video_cache = VideoCache(
                    size=tuple(self.cache_frame_size),
                    num_workers=self.cache_video_workers,
                )
                episodes_to_cache = (
                    self.episodes
                    if self.episodes is not None
                    else range(self.meta.total_episodes)
                )
                print(
                    f"[LeRobotDataset] Caching {len(episodes_to_cache)} episodes' video frames..."
                )
                self.video_cache.load(
                    episodes_to_cache, self.meta, self.load_video_keys
                )
            else:
                print("[LeRobotDataset] Not caching video frames.")

    def load_cached_video(self):
        self.video_cache = VideoFileCache.from_cache_dir(
            self.root / "video_cache", num_workers=self.cache_video_workers
        )

    def push_to_hub(
        self,
        tags: list | None = None,
        license: str | None = "apache-2.0",
        push_videos: bool = True,
        private: bool = False,
        **card_kwargs,
    ) -> None:
        if not self.consolidated:
            logging.warning(
                "You are trying to upload to the hub a LeRobotDataset that has not been consolidated yet. "
                "Consolidating first."
            )
            self.consolidate()
        ignore_patterns = ["images/"]
        if not push_videos:
            ignore_patterns.append("videos/")
        create_repo(
            repo_id=self.repo_id,
            private=private,
            repo_type="dataset",
            exist_ok=True,
        )
        upload_folder(
            repo_id=self.repo_id,
            folder_path=self.root,
            repo_type="dataset",
            ignore_patterns=ignore_patterns,
        )
        card = create_lerobot_dataset_card(
            tags=tags, dataset_info=self.meta.info, license=license, **card_kwargs
        )
        card.push_to_hub(repo_id=self.repo_id, repo_type="dataset")
        create_branch(
            repo_id=self.repo_id, branch=CODEBASE_VERSION, repo_type="dataset"
        )

    def pull_from_repo(
        self,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
    ) -> None:
        snapshot_download(
            self.repo_id,
            repo_type="dataset",
            revision=self.meta._hub_version,
            local_dir=self.root,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            local_files_only=self.local_files_only,
        )

    def download_episodes(self, download_videos: bool = True) -> None:
        """Downloads the dataset from the given 'repo_id' at the provided version. If 'episodes' is given, this
        will only download those episodes (selected by their episode_index). If 'episodes' is None, the whole
        dataset will be downloaded. Thanks to the behavior of snapsload_dataset"""
        # TODO(rcadene, aliberts): implement faster transfer
        # https://huggingface.co/docs/huggingface_hub/en/guides/download#faster-downloads
        files = None
        ignore_patterns = None if download_videos else "videos/"
        if self.episodes is not None:
            files = [
                str(self.meta.get_data_file_path(ep_idx)) for ep_idx in self.episodes
            ]
            if len(self.meta.video_keys) > 0 and download_videos:
                video_files = [
                    str(self.meta.get_video_file_path(ep_idx, vid_key))
                    for vid_key in self.meta.video_keys
                    for ep_idx in self.episodes
                ]
                files += video_files

        self.pull_from_repo(allow_patterns=files, ignore_patterns=ignore_patterns)

    def load_hf_dataset(self) -> datasets.Dataset:
        """hf_dataset contains all the observations, states, actions, rewards, etc."""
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

        # TODO(aliberts): hf_dataset.set_format("torch")
        hf_dataset.set_transform(
            hf_transform_to_torch
        )  # This already adds ToTensor() to the images

        return hf_dataset

    def update_delta_timestamps(
        self, delta_timestamps: dict[list[float]] | None = None
    ):
        # TODO: Not updated to new format.
        self.delta_timestamps = delta_timestamps
        check_delta_timestamps(self.delta_timestamps, self.fps, self.tolerance_s)
        self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)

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
    def features(self) -> dict[str, dict]:
        return self.meta.features

    @property
    def hf_features(self) -> datasets.Features:
        """Features of the hf_dataset."""
        if self.hf_dataset is not None:
            return self.hf_dataset.features
        else:
            return get_hf_features_from_features(self.features)

    def _get_query_indices(
        self, idx: int, ep_idx_loaded: int
    ) -> tuple[dict[str, list[int | bool]], dict[str, list[bool]]]:
        """Get query indices and padding for the current episode.

        Args:
            idx (int): Global frame index in the dataset.
            ep_idx (int): episode index in the dataset - not the actual episode index.

        Returns:
            tuple[dict[str, list[int | bool]], dict[str, list[bool]]]: query_indices, padding
        """
        ep_start = self.episode_data_index["from"][ep_idx_loaded]
        ep_end = self.episode_data_index["to"][ep_idx_loaded]
        query_indices = {
            key: [
                max(ep_start.item(), min(ep_end.item() - 1, idx + delta))
                for delta in delta_idx
            ]
            for key, delta_idx in self.delta_indices.items()
        }  # query absolute indices in the whole dataset. {"observation": [...], "action": [...]}
        padding = None
        if self.debug_sampling:
            padding = {  # Pad values outside of current episode range
                f"{key}_is_pad": torch.BoolTensor(
                    [
                        (idx + delta < ep_start.item()) | (idx + delta >= ep_end.item())
                        for delta in delta_idx
                    ]
                )
                for key, delta_idx in self.delta_indices.items()
            }
        return query_indices, padding

    def _get_video_query_indices(
        self, idx: int, ep_idx_loaded: int
    ) -> tuple[dict[str, list[int | bool]]]:
        """get video query indices in the current episode.

        Args:
            idx (int): Global frame index in the dataset.
            ep_idx (int): episode index in the dataset - not the actual episode index.

        Returns:
            tuple[dict[str, list[int | bool]]]: Local frame indices in the current episode.
        """
        ep_start = self.episode_data_index["from"][ep_idx_loaded]
        if self.delta_indices is None:
            return [idx - ep_start.item()]  # Local frame index in the current episode.
        ep_end = self.episode_data_index["to"][ep_idx_loaded]
        delta_indices = [
            max(ep_start.item(), min(ep_end.item() - 1, idx + delta)) - ep_start.item()
            for delta in self.delta_indices[OBS_PREFIX]
        ]
        query_video_indices = {
            key: delta_indices for key in self.load_video_keys
        }  # query relative indices in the current episode.
        return query_video_indices

    # def _query_hf_dataset_legacy(self, query_indices: dict[str, list[int]]) -> dict:
    #     """TODO: Legacy
    #     """
    #     return {
    #         key: torch.stack(self.hf_dataset.select(q_idx)[key])
    #         for key, q_idx in query_indices.items()
    #         if key not in self.meta.video_keys
    #     }

    def _query_hf_dataset(self, query_indices: dict[str, list[int]]) -> dict:
        """
        Query all the keys in the hf dataset except for video keys.
        We simplified the query by assuming all observation keys share the same query_indices (same num of obs steps),
        while the action key has its own query_indices.

        Args:
            query_indices (dict[str, list[int]]): {"observation": [...], "action": [...]}

        Returns:
            dict: {"feature_key": torch.Tensor, ..., "action": torch.Tensor}
        """
        query_result = {}
        observation_query = self.hf_dataset.select(query_indices[OBS_PREFIX])
        for key in self.load_state_keys + self.load_image_keys:
            key_query_result = torch.stack(observation_query[key])
            if key_query_result.ndim == 1:
                key_query_result = key_query_result.unsqueeze(-1)
            query_result[key] = key_query_result
        action_query = self.hf_dataset.select(query_indices[ACTION])
        for key in self.load_action_keys:
            key_query_result = torch.stack(action_query[key])
            if key_query_result.ndim == 1:
                key_query_result = key_query_result.unsqueeze(-1)
            query_result[key] = key_query_result
        return query_result

    def _get_query_timestamps(
        self,
        current_ts: float,
        query_indices: dict[str, list[int]] | None = None,
    ) -> dict[str, list[float]]:
        # TODO: Legacy method.
        query_timestamps = {}
        for key in self.load_video_keys:
            if query_indices is not None and key in query_indices:
                timestamps = self.hf_dataset.select(query_indices[key])["timestamp"]
                query_timestamps[key] = torch.stack(timestamps).tolist()
            else:
                query_timestamps[key] = [current_ts]

        return query_timestamps

    def _query_videos(
        self,
        query_timestamps: dict[str, list[float]],
        ep_idx: int,
        decoder: str = "torchvision",
    ) -> dict:
        # TODO: Legacy method.
        # This ep_idx is the actual episode index, not the index in the dataset.
        # As we are looking for actual video from episode.
        """Note: When using data workers (e.g. DataLoader with num_workers>0), do not call this function
        in the main process (e.g. by using a second Dataloader with num_workers=0). It will result in a
        Segmentation Fault. This probably happens because a memory reference to the video loader is created in
        the main process and a subprocess fails to access it.
        """
        item = {}
        # This is not efficient.
        for vid_key, query_ts in query_timestamps.items():
            video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
            if decoder == "torchvision":
                frames = decode_video_frames_torchvision(
                    video_path, query_ts, self.tolerance_s, self.video_backend
                )
            elif decoder == "torchcodec":
                frames = decode_video_frames_torchcodec(
                    video_path, query_ts, self.tolerance_s, self.video_backend
                )
            elif decoder == "decord":
                frames = decode_video_frames_decord(
                    video_path, query_ts, self.tolerance_s, self.video_backend,
                    gpu_id=0
                )
            else:
                raise ValueError(f"Unsupported decoder: {decoder}")
            item[vid_key] = frames.squeeze(0)
        return item

    def _add_padding_keys(self, item: dict, padding: dict[str, list[bool]]) -> dict:
        for key, val in padding.items():
            item[key] = torch.BoolTensor(val)
        return item

    def __len__(self):
        return self.num_frames

    def _getitem_online_query(self, idx) -> dict:
        # TODO: Legacy sampling code - query video frames using torchvision.io
        hf_item = self.hf_dataset[idx]
        if self.debug_sampling:
            item = hf_item
        else:
            item = {}
        ep_idx = hf_item["episode_index"].item()  # actual episode index
        query_indices = None
        ep_index_in_dataset = (
            self.episodes.index(ep_idx) if self.episodes is not None else ep_idx
        )  # episode index in the dataset
        if self.delta_indices is not None:
            # delta indices must be set if using multiple steps of observations.
            query_result, padding = self._getitem_hf_dataset(idx, ep_index_in_dataset)
            # print("Query result: ", query_result.keys())
            if self.debug_sampling:
                item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = (
                    val  # update low dim features with multiple steps of observations.
                )
        # Concat all action keys into one "action" key.
        action_cat = [item.pop(key) for key in self.load_action_keys]
        item[ACTION] = torch.cat(action_cat, dim=-1)
        if len(self.load_video_keys) > 0:
            current_ts = hf_item["timestamp"].item()  # timestamp from the dataset.
            query_timestamps = self._get_query_timestamps(current_ts, query_indices)
            video_frames = self._query_videos(query_timestamps, ep_idx)
            item = {**video_frames, **item}
        if self.image_transforms is not None:
            # Transform the images.
            for cam in self.load_camera_keys:
                if "mask" in cam:
                    # TODO(jihai): This is temporarily for reaching policy.
                    item[cam] = self.image_transforms_mask(item[cam])
                else:
                    item[cam] = self.image_transforms(item[cam])
        return item

    def _getitem_hf_dataset(self, idx, ep_index_loaded) -> tuple[dict, dict]:
        """Get items from the hf dataset, including all the keys except for video keys.

        Args:
            idx (int): Global frame index in the dataset.
            ep_index_in_dataset (int): this is the #th episode loaded in the dataset,
                not the actual episode index.
            action_relative_to_pose (str | None, optional): Override the action_relative_to_pose attribute if provided.
        Returns:
            tuple[dict, dict]: query_result, padding
        """
        # episode index in the dataset.
        query_indices, padding = self._get_query_indices(idx, ep_index_loaded)  #
        # print("Query indices: ", query_indices)
        # Only includes those in the query_indices and ignores the video keys.
        query_result = self._query_hf_dataset(query_indices)
        # =====Action / pose Pre-processing.=====
        # 1. First convert all actions to the same rep.
        if len(self.action_conversions) > 0:
            for key, value in self.action_conversions.items():
                # Value is prepared in __init__(), containing all the rep specific params.
                query_result[key] = torch.from_numpy(
                    PoseGripperAction.convert(
                        query_result[key],
                        **value,
                    ).astype(np.float32)
                )
        # 2. Relative action conversion. TODO: Unify this with the action conversion.
        if self.action_relative_to_pose is not None:
            # TODO: Hardcoded to use rotation_6d.
            assert (
                self.delta_indices is not None
            ), "Delta indices must be set to prepare relative action stats."
            for key, pose_key in zip(
                self.load_action_keys, self.action_relative_to_pose
            ):
                if pose_key is not None:
                    query_result[key] = self._get_relative_action(
                        parent_pose=query_result[pose_key][-1],
                        action=query_result[key],
                        action_rep=self.load_action_repr,
                        pose_rep=self.load_pose_repr,
                    )
        # 3. Pose conversion.
        # TODO(siyuan): Pose conversion, now not necessary cuz we are using 6d pose.
        # if self.pose_conversions is not None:
        #     for key, value in self.pose_conversions.items():
        #         query_result[key] = torch.from_numpy(PoseGripperAction.convert(
        #             query_result[key],
        #             **value,
        #         ).astype(np.float32))
        return query_result, padding

    def _getitem_video_frames(self, idx, ep_idx, ep_index_loaded) -> dict:
        """Get video frames from the cache.

        Args:
            idx (int): Global frame index in the dataset.
            ep_idx (int): Actual episode index.
            ep_index_in_dataset (int): this is the #th episode loaded in the dataset,
                not the actual episode index.
        Returns:
            dict: dicted of queriedvideo frames.
        """
        query_video_indices = self._get_video_query_indices(idx, ep_index_loaded)
        # print("Query video indices: ", query_video_indices, "ep_idx_loaded: ", ep_index_loaded, "ep_idx: ", ep_idx, "idx: ", idx)
        if self.cache_video_frames == "all" or self.cache_video_frames == "zarr":
            # query constructed cache with all video frames.
            video_frames = self.video_cache.query(ep_idx, query_video_indices)
        elif self.cache_video_frames == "current":
            # Blocking query - will update the cache dynamically so blocking may be needed.
            video_frames = self.video_cache.block_query(
                ep_idx, self.meta, query_video_indices
            )
        else:
            raise NotImplementedError(
                "Only 'all' and 'current' are supported for video caching."
            )
        return video_frames

    def __getitem__(self, idx) -> dict:
        # threadpool_limits(1)
        # Adapted: dynamic video caching.
        # if self.cache_video_frames is None:
        #     # TODO: this is to keep compatibility with the old code.
        #     # Also this might be still useful when computing stats.
        #     return self._getitem_online_query(idx)
        hf_dataset_item = self.hf_dataset[idx]  # does not include video frames.
        if self.debug_sampling:
            # Includes more information for debugging.
            item = hf_dataset_item
        else:
            # Only includes essential features for training.
            item = {}
        ep_idx = hf_dataset_item["episode_index"].item()
        # query_indices = None
        ep_index_loaded = (
            self.episodes.index(ep_idx) if self.episodes is not None else ep_idx
        )
        if self.delta_indices is not None:
            # delta indices must be set if using multiple steps of observations.
            # TODO: This will be refactored, moving out of lerobot dataset to a data_transform_fn.
            query_result, padding = self._getitem_hf_dataset(idx, ep_index_loaded)
            if self.debug_sampling:
                item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = (
                    val  # update low dim features with multiple steps of observations.
                )
        if self.stats_compute_query:
            return item
        if self.composed_action_output:
            # Concat all action keys into one "action" key in the specified order.
            # In current impl, disabled when calculating stats.
            action_cat = [item.pop(key) for key in self.load_action_keys]
            # print("Action cat: ", action_cat)
        item[ACTION] = torch.cat(action_cat, dim=-1)
        # This is for turning off image / video frame loading during stats computation.
        if len(self.load_video_keys) > 0:
            video_frames = self._getitem_video_frames(idx, ep_idx, ep_index_loaded)
            # Convert to float32 and normalize to [0, 1].
            video_frames = dict_apply(
                video_frames, lambda x: x.type(torch.float32) / 255.0
            )
            item = {**item, **video_frames}
        if self.image_transforms is not None:
            # Transform the images.
            for cam in self.load_camera_keys:
                if "mask" in cam:
                    # TODO(jihai): This is temporarily for reaching policy.
                    item[cam] = self.image_transforms_mask(item[cam])
                else:
                    item[cam] = self.image_transforms(item[cam])
        return item

    def _get_relative_action(
        self,
        parent_pose: torch.Tensor,
        action: torch.Tensor,
        action_rep: str,
        pose_rep: str,
    ) -> torch.Tensor:
        """Parent pose. TODO: Support 3 pts action.

        Args:
            parent_pose (torch.Tensor): (9,) in position + rotation_6d.
            action (torch.Tensor): (N, 10) in position + rotation_6d + gripper
                or (N, 9) in position + rotation_6d.

        Returns:
            torch.Tensor: relative actions
        """
        # TODO: Use latest action class.
        gripper = action[..., -1:]  # This handles the case when action is 10D or 9D.
        action_abs_tf = Transform.from_rep(action[..., :-1], from_rep=action_rep)
        # s_0 pose tf
        parent_pose_tf = Transform.from_rep(parent_pose, from_rep=pose_rep)
        action_rel = (
            action_abs_tf.to_relative(parent_pose_tf)
            .to_rep(action_rep)
            .astype(np.float32)
        )  # (T, 9)
        return torch.from_numpy(
            np.concatenate([action_rel, gripper], axis=-1)
        )  # (T, 10)

    def _get_self_dataloader(
        self,
        batch_size: int = 64,
        shuffle: bool = False,
        num_workers: int = 8
    ):
        return torch.utils.data.DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers
        )

    def prepare_action_stats(self):
        """Prepare action stats for relative action stats computation.
        """
        if self.use_relative_action:
            for action_key, pose_key in self.action_relative_to_pose.items():
                self._get_rel_action_stats(action_key, pose_key)
        else:
            for action_key in self.load_action_keys:
                self._get_abs_action_stats(action_key)

    @torch.no_grad()
    def _get_rel_action_stats(
        self,
        action_key: str,
        pose_key: str
    ):
        """Prepare relative action stats.

        Args:
            delta_indices (dict | None, optional): Override the default delta indices. 
                Set this if calling this function after data collection.

        Returns:
            _type_: _description_
        """
        assert self.delta_timestamps is not None, \
            "Delta indices must be set to prepare relative action stats."
        if self.meta.stats is not None \
            and ACTION_REL_KEY_IN_STATS.format(action_key) in self.meta.stats \
                and self.load_action_repr in self.meta.stats[ACTION_REL_KEY_IN_STATS.format(action_key)]:
            cached_delta_timestamps = self.meta.info["features"][action_key]["delta_timestamps"]
            cached_action_relative_to_pose = self.meta.info["features"][action_key]["relative_to_pose"]
            if len(cached_delta_timestamps) == len(self.delta_timestamps[ACTION]) \
                and np.allclose(cached_delta_timestamps, self.delta_timestamps[ACTION], atol=1e-3) \
                    and cached_action_relative_to_pose == pose_key:
                logging.info(
                    f"Using cached relative action stats for {action_key}; repr: {self.load_action_repr}; relative to pose: {pose_key}."
                )
                return self.meta.stats[ACTION_REL_KEY_IN_STATS.format(action_key)][self.load_action_repr]
            else:
                logging.info(
                    f"Delta indices changed, recomputing relative action stats for {action_key}."
                )
                logging.info(
                    f"Conflicted indices: {cached_delta_timestamps} vs {self.delta_timestamps[ACTION]}"
                )
                logging.info(
                    f"Relative to pose: {cached_action_relative_to_pose} vs {pose_key}"
                )
        logging.info(f"Preparing relative action stats for {action_key}.")
        this_dataloader = self._get_self_dataloader(
            batch_size=128,
            shuffle=False,
            num_workers=32
        )
        relative_actions = []
        # Disable video frame loading.
        self.stats_compute_query = True
        self
        # Iterate over all data
        for batch in tqdm(this_dataloader):
            batch_action = batch[action_key].flatten(start_dim=0, end_dim=-2).numpy()  # (B*T, action_dim)
            relative_actions.append(batch_action)
        relative_actions = np.concatenate(relative_actions, axis=0)  # (n_frame*T, action_dim) in relative frame.
        # Restore the original settings.
        self.stats_compute_query = False
        # Generate stats.
        stats = array_to_stats(relative_actions)  # TODO: Implement this.
        # Save to stats.yaml
        if ACTION_REL_KEY_IN_STATS.format(action_key) not in self.meta.stats:
            self.meta.stats[ACTION_REL_KEY_IN_STATS.format(action_key)] = {}
        self.meta.stats[ACTION_REL_KEY_IN_STATS.format(action_key)][self.load_action_repr] = stats
        serialized_stats = serialize_dict(self.meta.stats)
        write_json(serialized_stats, self.root / STATS_PATH)
        # Update relativity info to info.yaml
        self.meta.info["features"][action_key]["relative_to_pose"] = pose_key
        self.meta.info["features"][action_key]["delta_timestamps"] = \
            self.delta_timestamps[ACTION]
        write_json(self.meta.info, self.root / INFO_PATH)
        del relative_actions
        return stats

    @torch.no_grad()
    def _get_abs_action_stats(
        self,
        action_key: str
    ):
        """Prepare relative action stats.

        Args:
            delta_indices (dict | None, optional): Override the default delta indices. 
                Set this if calling this function after data collection.

        Returns:
            _type_: _description_
        """
        if self.meta.stats is not None \
            and action_key in self.meta.stats \
                and self.load_action_repr in self.meta.stats[action_key]:
            logging.info(f"Using cached abs action stats for {action_key} in repr {self.load_action_repr}")
            return self.meta.stats[action_key][self.load_action_repr]
        # TF class.
        logging.info(f"Preparing abs action stats for {action_key} in repr {self.load_action_repr}.")
        this_dataloader = self._get_self_dataloader(batch_size=64, shuffle=False, num_workers=16)
        actions = []
        # Disable video frame loading.
        self.stats_compute_query = True
        for batch in tqdm(this_dataloader):
            batch_action = batch[action_key].flatten(start_dim=0, end_dim=-2).numpy()
            actions.append(batch_action)
        actions = np.concatenate(actions, axis=0)  # (n_frame*T, 10) in relative frame.
        self.stats_compute_query = False
        stats = array_to_stats(actions)
        # Create new stats in the meta.stats
        self.meta.stats[action_key][self.load_action_repr] = stats
        serialized_stats = serialize_dict(self.meta.stats)
        write_json(serialized_stats, self.root / STATS_PATH)
        # # No need to update info.yaml. 
        # write_json(self.meta.info, self.root / INFO_PATH)
        del actions
        logging.info(
            f"Absolute action stats in rep: {self.load_action_repr} saved to {self.root / STATS_PATH}."
        )
        return stats

    def get_normalizer(self) -> LinearNormalizer:
        """Get normalizer for all the feature keys.

        Args:
            delta_indices (dict | None, optional): Override the default delta indices.
                Set this if calling this function after data collection.
            action_relative_to_pose (str | None, optional): Override the default action_relative_to_pose attribute.
        """
        assert (
            self.meta.stats is not None
        ), "Stats must be computed before getting normalizer, run consolidate() first."
        normalizer = LinearNormalizer()
        for key in self.load_camera_keys + self.load_state_keys:
            stats = self.meta.stats.get(key, None)
            if stats is None:
                raise ValueError(f"Stats for key {key} not found.")
            rep = self.meta.features[key].get(
                "rep", None
            )  # Determine if the feature is pose-related
            if rep is not None:
                normalizer_type = OBS_NORMALIZER_KEY_PREFIX.format(self.load_pose_repr)
            else:
                normalizer_type = OBS_NORMALIZER_KEY_PREFIX.format(
                    self.meta.features[key]["dtype"]
                )
            normalizer[key] = NORMALIZER_FACTORY.get_normalizer(
                key=normalizer_type, stats=stats
            )

        action_normalizer_list = []
        abs_action = self.action_relative_to_pose is None
        for idx, key in enumerate(self.load_action_keys):
            rep = self.meta.features[key].get(
                "rep", None
            )  # Determine if the feature is pose-related
            if rep is not None:
                normalizer_type = ACTION_NORMALIZER_KEY_PREFIX.format(
                    self.load_action_repr
                )
                if not abs_action:
                    pose_key = self.action_relative_to_pose[idx]
                    stats = self._get_rel_action_stats(key, pose_key)
                else:
                    stats = self._get_abs_action_stats(key)
            else:
                normalizer_type = ACTION_NORMALIZER_KEY_PREFIX.format(key)
                stats = self.meta.stats[key]
            this_normalizer = NORMALIZER_FACTORY.get_normalizer(
                key=normalizer_type, stats=stats, abs_action=abs_action
            )
            action_normalizer_list.append(this_normalizer)

        if self.composed_action_output:
            normalizer[ACTION] = NORMALIZER_FACTORY.compose_normalizers(
                action_normalizer_list
            )
        else:
            for action_key, this_normalizer in zip(
                self.load_action_keys, action_normalizer_list
            ):
                normalizer[action_key] = this_normalizer

        # for key in self.load_feature_keys:
        #     # This contains all the keys to normalize, including state, action, and image.
        #     # Only get normalizer that is for training.
        #     if key.startswith("observation_"):
        #         # idk
        #         stats = this_stats[key]
        #         if "pose" in key:
        #             # TODO(siyuan): also add getting normalizer from rep.
        #             # 9D pose - only normalize position.
        #             this_normalizer = pose9d_normalizer_from_stat(stats)
        #         elif key in self.load_camera_keys:
        #             # Image key. Value should be within [0, 1].
        #             this_normalizer = get_image_range_normalizer()
        #         else:
        #             this_normalizer = get_range_normalizer_from_stat(stats)
        #     elif key.startswith("action"):
        #         # TODO: handle dual arm.
        #         key = "action"
        #         if self.action_relative_to_pose is not None:
        #             stats = self._get_relative_action_stats(self.load_action_repr)
        #             this_normalizer = get_action_normalizer(stats, self.load_action_repr, abs_action=False)
        #         else:
        #             stats = self._get_absolute_action_stats(self.load_action_repr)
        #             this_normalizer = get_action_normalizer(stats, self.load_action_repr, abs_action=True)
        #             # this_normalizer = action10d_normalizer_from_stat(stats, abs_action=True)
        #     else:
        #         # Unnecessary keys, including timestamp, frame_index, etc.
        #         continue
        # normalizer[key] = this_normalizer
        return normalizer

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

    def create_episode_buffer(self, episode_index: int | None = None) -> dict:
        """Create an episode buffer.

        Args:
            episode_index (int | None, optional): Index of the episode to create the buffer for. Defaults to None.
        """
        # FOR DATA COLLECTION.
        current_ep_idx = (
            self.meta.total_episodes if episode_index is None else episode_index
        )
        return {
            "size": 0,
            **{
                key: current_ep_idx if key == "episode_index" else []
                for key in self.features
            },
        }

    def _get_image_file_path(
        self, episode_index: int, image_key: str, frame_index: int
    ) -> Path:
        # FOR DATA COLLECTION.
        fpath = DEFAULT_IMAGE_PATH.format(
            image_key=image_key, episode_index=episode_index, frame_index=frame_index
        )
        return self.root / fpath

    def _save_image(
        self, image: torch.Tensor | np.ndarray | PIL.Image.Image, fpath: Path
    ) -> None:
        # FOR DATA COLLECTION.
        if self.image_writer is None:
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
            write_image(image, fpath)
        else:
            self.image_writer.save_image(image=image, fpath=fpath)

    def add_frame(self, frame: dict) -> None:
        """
        This function only adds the frame to the episode_buffer. Apart from images — which are written in a
        temporary directory — nothing is written to disk. To save those frames, the 'save_episode()' method
        then needs to be called.
        """
        # FOR DATA COLLECTION.
        # TODO(aliberts, rcadene): Add sanity check for the input, check it's numpy or torch,
        # check the dtype and shape matches, etc.

        if self.episode_buffer is None:
            self.episode_buffer = self.create_episode_buffer()

        frame_index = self.episode_buffer["size"]
        timestamp = (
            frame.pop("timestamp") if "timestamp" in frame else frame_index / self.fps
        )
        self.episode_buffer["frame_index"].append(frame_index)
        self.episode_buffer["timestamp"].append(timestamp)

        for key in frame:
            if key not in self.features:
                raise ValueError(key)

            if self.features[key]["dtype"] not in ["image", "video"]:
                item = (
                    frame[key].numpy()
                    if isinstance(frame[key], torch.Tensor)
                    else frame[key]
                )
                self.episode_buffer[key].append(
                    item
                )  # low-dim features are saved as numpy arrays in memory.
            elif self.features[key]["dtype"] in ["image", "video"]:
                # images and videos are saved as file paths in the episode buffer.
                img_path = self._get_image_file_path(
                    episode_index=self.episode_buffer["episode_index"],
                    image_key=key,
                    frame_index=frame_index,
                )
                if frame_index == 0:
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                self._save_image(frame[key], img_path)
                self.episode_buffer[key].append(str(img_path))

        self.episode_buffer["size"] += 1

    def save_episode(
        self,
        task: str,
        encode_videos: bool = True,
        episode_data: dict | None = None,
        additional_metadata: dict = {},
        # relative_action_stats: bool = False, # TODO: Add relative action stats computation.
    ) -> None:
        # FOR DATA COLLECTION.
        """
        This will save to disk the current episode in self.episode_buffer. Note that since it affects files on
        disk, it sets self.consolidated to False to ensure proper consolidation later on before uploading to
        the hub.

        Use 'encode_videos' if you want to encode videos during the saving of this episode. Otherwise,
        you can do it later with dataset.consolidate(). This is to give more flexibility on when to spend
        time for video encoding.
        """
        if not episode_data:
            episode_buffer = self.episode_buffer
        # Get length and index of the episode for sanity check.
        episode_length = episode_buffer.pop("size")
        episode_index = episode_buffer["episode_index"]
        if (
            episode_index != self.meta.total_episodes
        ):  # checks if this is the ${totoal_episodes + 1} episode to be saved.
            # TODO(aliberts): Add option to use existing episode_index
            raise NotImplementedError(
                "You might have manually provided the episode_buffer with an episode_index that doesn't "
                "match the total number of episodes in the dataset. This is not supported for now."
            )
        # No frames in the episode buffer.
        if episode_length == 0:
            # We shouldn't raise an error here - common case when episode aborted.
            logging.warning(
                "You must add one or several frames with `add_frame` before calling `add_episode`."
            )
            return False
        # Get the task index for the current episode.
        task_index = self.meta.get_task_index(task)

        # Check if the episode buffer has all the features.
        if not set(episode_buffer.keys()) == set(self.features):
            raise ValueError()
        for key, ft in self.features.items():
            if key == "index":
                episode_buffer[key] = np.arange(
                    self.meta.total_frames, self.meta.total_frames + episode_length
                )
            elif key == "episode_index":
                episode_buffer[key] = np.full((episode_length,), episode_index)
            elif key == "task_index":
                episode_buffer[key] = np.full((episode_length,), task_index)
            elif ft["dtype"] in ["image", "video"]:
                continue
            elif len(ft["shape"]) == 1 and ft["shape"][0] == 1:
                episode_buffer[key] = np.array(episode_buffer[key], dtype=ft["dtype"])
            elif len(ft["shape"]) == 1 and ft["shape"][0] > 1:
                episode_buffer[key] = np.stack(episode_buffer[key])
            else:
                raise ValueError(key)
        self._wait_image_writer()
        # Save all the features to parquet file.
        self._save_episode_table(episode_buffer, episode_index)
        # Save the episode metadata to the dataset.
        self.meta.save_episode(
            episode_index,
            episode_length,
            task,
            task_index,
            additional_metadata=additional_metadata,
        )
        # Encode the videos for the current episode.
        if encode_videos and len(self.meta.video_keys) > 0:
            # Normally not recommended to call this function here.
            video_paths = self.encode_episode_videos(episode_index)
            for key in self.meta.video_keys:
                episode_buffer[key] = video_paths[key]
        del self.episode_buffer  # TODO: Is this needed to free up memory usage?
        # TODO: A better way is to free up the low-dim features in the dataset, not only the episode buffer.
        if not episode_data:  # Reset the buffer
            self.episode_buffer = self.create_episode_buffer()
        # Reset the consolidated flag - need to consolidate (includes stats computation and video encoding).
        self.consolidated = False
        return True

    def _save_episode_table(self, episode_buffer: dict, episode_index: int) -> None:
        # Save all the features to parquet file.
        episode_dict = {key: episode_buffer[key] for key in self.hf_features}
        ep_dataset = datasets.Dataset.from_dict(
            episode_dict, features=self.hf_features, split="train"
        )
        ep_data_path = self.root / self.meta.get_data_file_path(ep_index=episode_index)
        ep_data_path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(ep_dataset, ep_data_path)

    def clear_episode_buffer(self) -> None:
        if self.episode_buffer is None:
            # Handle the case where no episode buffer is created.
            print("[LeRobotDataset] No episode buffer to created.")
            return
        episode_index = self.episode_buffer["episode_index"]
        if self.image_writer is not None:
            for cam_key in self.meta.camera_keys:
                img_dir = self._get_image_file_path(
                    episode_index=episode_index, image_key=cam_key, frame_index=0
                ).parent
                if img_dir.is_dir():
                    shutil.rmtree(img_dir)
        # Reset the buffer
        self.episode_buffer = self.create_episode_buffer()

    def start_image_writer(self, num_processes: int = 0, num_threads: int = 4) -> None:
        if isinstance(self.image_writer, AsyncImageWriter):
            logging.warning(
                "You are starting a new AsyncImageWriter that is replacing an already existing one in the dataset."
            )

        self.image_writer = AsyncImageWriter(
            num_processes=num_processes,
            num_threads=num_threads,
        )

    def stop_image_writer(self) -> None:
        """
        Whenever wrapping this dataset inside a parallelized DataLoader, this needs to be called first to
        remove the image_write in order for the LeRobotDataset object to be pickleable and parallelized.
        """
        if self.image_writer is not None:
            self.image_writer.stop()
            self.image_writer = None

    def _wait_image_writer(self) -> None:
        """Wait for asynchronous image writer to finish."""
        if self.image_writer is not None:
            self.image_writer.wait_until_done()

    def encode_videos(self) -> None:
        """
        Use ffmpeg to convert frames stored as png into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """

        for ep_idx in range(self.meta.total_episodes):
            self.encode_episode_videos(ep_idx)

    def encode_episode_videos(self, episode_index: int) -> dict:
        """
        Use ffmpeg to convert frames stored as png into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        # import time # TODO: remove this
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
            # time.sleep(1) # TODO this is temporary to avoid collision.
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
        assert len(video_files) == self.num_episodes * len(self.meta.video_keys)

        parquet_files = list(self.root.rglob("*.parquet"))
        assert len(parquet_files) == self.num_episodes

        if run_compute_stats:
            self.stop_image_writer()
            # TODO(aliberts): refactor stats in save_episodes
            self.meta.stats = compute_stats(self)
            this_rep_action_stats = self.meta.stats[ACTION]
            # TODO: support more action keys.
            this_action_rep = self.meta.features[self.meta.action_keys[0]]["rep"]
            self.meta.stats[ACTION] = {this_action_rep: this_rep_action_stats}
            print(f"Saving stats for action representation: {this_action_rep}")
            serialized_stats = serialize_dict(self.meta.stats)
            write_json(serialized_stats, self.root / STATS_PATH)
            self.consolidated = True
        else:
            logging.warning(
                "Skipping computation of the dataset statistics, dataset is not fully consolidated."
            )

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        root: str | Path | None = None,
        robot=None,
        robot_type: str | None = None,
        features: dict | None = None,
        use_videos: bool = True,
        tolerance_s: float = 1e-4,
        image_writer_processes: int = 0,
        image_writer_threads: int = 0,
        video_backend: str | None = None,
    ) -> "LeRobotDataset":
        """Create a LeRobot Dataset from scratch in order to record data.

        Args:
            repo_id (str): Hugging Face repository ID, e.g. "qtus/reach_tape_xarm"
            fps (int): Frames per second used during data collection.
            root (str | Path | None, optional): Path to the dataset on disk. Defaults to None.
            robot (Robot | None, optional): WE DON'T USE THIS ARGUMENT.
            robot_type (str | None, optional): WE SHOULD PASS THIS ARGUMENT.
            features (dict | None, optional): WE SHOULD PASS THIS ARGUMENT.
            use_videos (bool, optional): WE SHOULD PASS THIS ARGUMENT.
            tolerance_s (float, optional):
            image_writer_processes (int, optional):
            image_writer_threads (int, optional):
            video_backend (str | None, optional):
        """
        obj = cls.__new__(cls)
        obj.meta = LeRobotDatasetMetadata.create(
            repo_id=repo_id,
            fps=fps,
            root=root,
            robot=robot,
            robot_type=robot_type,
            features=features,
            use_videos=use_videos,
        )
        obj.repo_id = obj.meta.repo_id
        obj.root = obj.meta.root
        obj.local_files_only = obj.meta.local_files_only
        obj.tolerance_s = tolerance_s
        obj.image_writer = None

        if image_writer_processes or image_writer_threads:
            obj.start_image_writer(image_writer_processes, image_writer_threads)

        # TODO(aliberts, rcadene, alexander-soare): Merge this with OnlineBuffer/DataBuffer
        obj.episode_buffer = (
            obj.create_episode_buffer()
        )  # Created at the very beginning.

        # This bool indicates that the current LeRobotDataset instance is in sync with the files on disk. It
        # is used to know when certain operations are need (for instance, computing dataset statistics). In
        # order to be able to push the dataset to the hub, it needs to be consolidated first by calling
        # self.consolidate().
        obj.consolidated = True
        obj.episodes = None
        # obj.delta_timestamps = None
        # obj. = None
        obj.hf_dataset = None
        obj.image_transforms = None
        obj.delta_timestamps = None
        obj.delta_indices = None
        obj.episode_data_index = None
        obj.video_backend = video_backend if video_backend is not None else "pyav"
        obj.cache_video_frames = (
            None  # cache 'all' at once or 'current' on the fly or None.
        )
        # Added: abs_action to set abs or rel action.
        obj.action_relative_to_pose = None
        obj.video_cache = None
        obj.debug_sampling = True
        obj.load_state_keys = obj.meta.state_keys  # Used in _query_hf_dataset
        obj.load_action_keys = obj.meta.action_keys
        obj.load_camera_keys = obj.meta.camera_keys
        obj.load_feature_keys = (
            obj.load_state_keys + obj.load_action_keys + obj.load_camera_keys
        )
        obj.load_action_repr = obj.features[obj.meta.action_keys[0]]["rep"]
        print(f"dataset_action_rep: {obj.load_action_repr}")
        print(f"dataset_action_keys: {obj.load_action_keys}")
        print(f"dataset_state_keys: {obj.load_state_keys}")
        print(f"dataset_camera_keys: {obj.load_camera_keys}")
        # print(f"load_feature_keys: {obj.load_feature_keys}")
        return obj


# TODO: Adapt this to our needs.
class MultiLeRobotDataset(torch.utils.data.Dataset):
    """A dataset consisting of multiple underlying `LeRobotDataset`s.

    The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
    structure of `LeRobotDataset`.
    """

    # TODO(dataset): Add docstring
    def __init__(
        self,
        repo_ids: list[str],
        root: str | Path | None = None,
        episodes: dict | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerances_s: dict | None = None,
        download_videos: bool = True,
        local_files_only: bool = False,
        video_backend: str | None = None,
    ):
        super().__init__()
        self.repo_ids = repo_ids
        self.root = Path(root) if root else LEROBOT_HOME
        self.tolerances_s = (
            tolerances_s if tolerances_s else {repo_id: 1e-4 for repo_id in repo_ids}
        )
        # Construct the underlying datasets passing everything but `transform` and `delta_timestamps` which
        # are handled by this class.
        self._datasets = [
            LeRobotDataset(
                repo_id,
                root=self.root / repo_id,
                episodes=episodes[repo_id] if episodes else None,
                image_transforms=image_transforms,
                delta_timestamps=delta_timestamps,
                tolerance_s=self.tolerances_s[repo_id],
                download_videos=download_videos,
                local_files_only=local_files_only,
                video_backend=video_backend,
            )
            for repo_id in repo_ids
        ]

        # Disable any data keys that are not common across all of the datasets. Note: we may relax this
        # restriction in future iterations of this class. For now, this is necessary at least for being able
        # to use PyTorch's default DataLoader collate function.
        self.disabled_features = set()
        intersection_features = set(self._datasets[0].features)
        for ds in self._datasets:
            intersection_features.intersection_update(ds.features)
        if len(intersection_features) == 0:
            raise RuntimeError(
                "Multiple datasets were provided but they had no keys common to all of them. "
                "The multi-dataset functionality currently only keeps common keys."
            )
        for repo_id, ds in zip(self.repo_ids, self._datasets, strict=True):
            extra_keys = set(ds.features).difference(intersection_features)
            logging.warning(
                f"keys {extra_keys} of {repo_id} were disabled as they are not contained in all the "
                "other datasets."
            )
            self.disabled_features.update(extra_keys)

        self.image_transforms = image_transforms
        self.delta_timestamps = delta_timestamps
        self.stats = aggregate_stats(self._datasets)

    @property
    def repo_id_to_index(self):
        """Return a mapping from dataset repo_id to a dataset index automatically created by this class.

        This index is incorporated as a data key in the dictionary returned by `__getitem__`.
        """
        return {repo_id: i for i, repo_id in enumerate(self.repo_ids)}

    @property
    def repo_index_to_id(self):
        """Return the inverse mapping if repo_id_to_index."""
        return {v: k for k, v in self.repo_id_to_index}

    @property
    def fps(self) -> int:
        """Frames per second used during data collection.

        NOTE: Fow now, this relies on a check in __init__ to make sure all sub-datasets have the same info.
        """
        return self._datasets[0].meta.info["fps"]

    @property
    def video(self) -> bool:
        """Returns True if this dataset loads video frames from mp4 files.

        Returns False if it only loads images from png files.

        NOTE: Fow now, this relies on a check in __init__ to make sure all sub-datasets have the same info.
        """
        return self._datasets[0].meta.info.get("video", False)

    @property
    def features(self) -> datasets.Features:
        features = {}
        for dataset in self._datasets:
            features.update(
                {
                    k: v
                    for k, v in dataset.hf_features.items()
                    if k not in self.disabled_features
                }
            )
        return features

    @property
    def camera_keys(self) -> list[str]:
        """Keys to access image and video stream from cameras."""
        keys = []
        for key, feats in self.features.items():
            if isinstance(feats, (datasets.Image, VideoFrame)):
                keys.append(key)
        return keys

    @property
    def video_frame_keys(self) -> list[str]:
        """Keys to access video frames that requires to be decoded into images.

        Note: It is empty if the dataset contains images only,
        or equal to `self.cameras` if the dataset contains videos only,
        or can even be a subset of `self.cameras` in a case of a mixed image/video dataset.
        """
        video_frame_keys = []
        for key, feats in self.features.items():
            if isinstance(feats, VideoFrame):
                video_frame_keys.append(key)
        return video_frame_keys

    @property
    def num_frames(self) -> int:
        """Number of samples/frames."""
        return sum(d.num_frames for d in self._datasets)

    @property
    def num_episodes(self) -> int:
        """Number of episodes."""
        return sum(d.num_episodes for d in self._datasets)

    @property
    def tolerance_s(self) -> float:
        """Tolerance in seconds used to discard loaded frames when their timestamps
        are not close enough from the requested frames. It is only used when `delta_timestamps`
        is provided or when loading video frames from mp4 files.
        """
        # 1e-4 to account for possible numerical error
        return 1 / self.fps - 1e-4

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        # Determine which dataset to get an item from based on the index.
        start_idx = 0
        dataset_idx = 0
        for dataset in self._datasets:
            if idx >= start_idx + dataset.num_frames:
                start_idx += dataset.num_frames
                dataset_idx += 1
                continue
            break
        else:
            raise AssertionError(
                "We expect the loop to break out as long as the index is within bounds."
            )
        item = self._datasets[dataset_idx][idx - start_idx]
        item["dataset_index"] = torch.tensor(dataset_idx)
        for data_key in self.disabled_features:
            if data_key in item:
                del item[data_key]

        return item

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  Repository IDs: '{self.repo_ids}',\n"
            f"  Number of Samples: {self.num_frames},\n"
            f"  Number of Episodes: {self.num_episodes},\n"
            f"  Type: {'video (.mp4)' if self.video else 'image (.png)'},\n"
            f"  Recorded Frames per Second: {self.fps},\n"
            f"  Camera Keys: {self.camera_keys},\n"
            f"  Video Frame Keys: {self.video_frame_keys if self.video else 'N/A'},\n"
            f"  Transformations: {self.image_transforms},\n"
            f")"
        )
