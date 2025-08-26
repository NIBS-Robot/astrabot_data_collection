"""
Author: Si-Yuan Huang
Date: 2025-03-31 09:39:29
LastEditors: junhao.tu
LastEditTime: 2025-06-06 06:46:08
FilePath: /code/projects/robot_learning/robot_learning/dataset/dataset_configs.py
Description:
- Trian dataset config.
- Record dataset config for data collection - TODO.
"""

import abc
import draccus
from dataclasses import dataclass, field
from typing import Optional, Callable, Dict, List, Tuple, Any
from robot_common.utils.torchvision_util import ImageAugmentationsConfig
from fsspec.spec import AbstractFileSystem

@dataclass
class BaseDatasetConfig(draccus.ChoiceRegistry, abc.ABC):
    """
    Base class for dataset configs.
    """

    @abc.abstractmethod
    def build(self, **kwargs):
        pass


@dataclass
class RecordLeRobotDatasetConfig:
    repo_id: str = "base_dataset"
    root: Optional[str] = None
    episodes: list[int] | None = None
    fps: int = 30
    use_videos: bool = True
    local_files_only: bool = True
    use_imagenet_stats: bool = False
    tolerance_s: float = 1e-3
    video_backend: str = "pyav"
    debug_sampling: bool = True
    # As per lerobot's suggestion to use 4 threads per camera.
    image_writer_threads_per_camera: int = 4


@BaseDatasetConfig.register_subclass("lerobot")
@dataclass
class TrainLeRobotDatasetConfig(BaseDatasetConfig):
    repo_id: str = "lerobot_dataset"
    root: Optional[str] = None
    episodes: Optional[List[int] | str] = None
    quality_filter: List[str] = field(default_factory=lambda: ["smooth", "corrected"])
    skill_id_filter: List[str] | None = None
    # Image augmentation config.
    image_transforms: ImageAugmentationsConfig = field(
        default_factory=ImageAugmentationsConfig
    )
    # === Caching video frames to speed up sampling. ===
    video_backend: str = "decord"  # [decord, cache_all, cache_zarr]
    cache_frame_size: Optional[Tuple[int, int]] = None  # TODO: Make it a ratio.
    cache_video_workers: int = 16
    normalize_images: bool = True
    # === Do not change. ===
    load_additional_info: bool = False
    load_prompt: bool = False
    local_files_only: bool = True
    download_videos: bool = False
    use_imagenet_stats: bool = False  # TODO: Remove this.
    feature_key_remapping: Dict[str, str] | None = None

    def build(
        self,
        dataset_postprocess: Callable | None = None,
        n_obs_steps: int | None = None,
        action_horizon: int | None = None,
        sample_fps: float | None = None,
        use_relative_action: bool | None = None,
        action_relative_to_pose: Dict[str, str] | None = None,
        long_horizon_training: bool = False,
        ignore_feature_keys: List[str] | None = None,
        meta_dict: Dict[str, Any] | None = None,
        filesystem: AbstractFileSystem | None = None,
        bucket_name: str | None = None,
        episodes: List[int] | None = None,
        nfs_dir: str | None = None,
    ):
        from policy_learning.dataset.lerobot_dataset_training import (
            LeRobotSingleDataset,
        )
        from robot_common.utils.torchvision_util import ImageTransforms

        image_augmentation = ImageTransforms(self.image_transforms)
        return LeRobotSingleDataset(
            repo_id=self.repo_id,
            root=self.root,
            episodes=self.episodes if self.episodes is not None else episodes,
            image_augmentation=image_augmentation,
            dataset_postprocess=dataset_postprocess,
            n_obs_steps=n_obs_steps,
            action_horizon=action_horizon,
            sample_fps=sample_fps,
            use_relative_action=use_relative_action,
            action_relative_to_pose=action_relative_to_pose,
            load_additional_info=self.load_additional_info,
            load_prompt=self.load_prompt,
            video_backend=self.video_backend,
            cache_frame_size=self.cache_frame_size,
            cache_video_workers=self.cache_video_workers,
            quality_filter=self.quality_filter,
            skill_id_filter=self.skill_id_filter,
            normalize_images=self.normalize_images,
            long_horizon_training=long_horizon_training,
            ignore_feature_keys=ignore_feature_keys,
            feature_key_remapping=self.feature_key_remapping,
            meta_dict=meta_dict,
            filesystem=filesystem,
            bucket_name=bucket_name,
            nfs_dir=nfs_dir,
        )


@BaseDatasetConfig.register_subclass("lerobot_multi")
@dataclass
class TrainLeRobotMultiDatasetConfig(BaseDatasetConfig):
    # TODO: refact this to per-single-dataset config with overrides.
    datasets: List[TrainLeRobotDatasetConfig]
    select_stats_from_datasets: List[int] | None = None
    load_additional_info: bool = False
    load_prompt: bool = True
    image_transforms: ImageAugmentationsConfig= field(
        default_factory=ImageAugmentationsConfig
    )
    # load_action_keys: List[str] | None = None,  # TODO: Remove this.
    video_backend: str | None = "decord"
    cache_frame_size: tuple[int, int] | None = None
    cache_video_workers: int | None = None
    quality_filter: List[str] = field(default_factory=lambda: ["smooth", "corrected"])
    skill_id_filter: List[str] | None = None
    normalize_images: bool = True  # Whether to normalize the images from 0-255 to 0-1.

    uncommon_feature_handling: str | None = "fill"
    percentile_mixing_method: str | None = "min_max"
    dataset_sampling_weights: List[float] | None = None
    balance_dataset_weights: bool = False
    seed: int = 42

    def __post_init__(self):
        # Override the configs.
        assert len(self.datasets) > 0, "At least one dataset is required."
        if self.dataset_sampling_weights is not None:
            assert len(self.datasets) == len(self.dataset_sampling_weights), \
                "The number of datasets and sampling weights must match."
        for dataset_config in self.datasets:
            # Override the configs, so that we don't need to pass them to each dataset instance.
            dataset_config.load_additional_info = self.load_additional_info
            dataset_config.load_prompt = self.load_prompt
            dataset_config.image_transforms = self.image_transforms
            dataset_config.video_backend = self.video_backend
            dataset_config.cache_frame_size = self.cache_frame_size
            dataset_config.cache_video_workers = self.cache_video_workers
            dataset_config.quality_filter = self.quality_filter
            dataset_config.skill_id_filter = self.skill_id_filter
            dataset_config.normalize_images = self.normalize_images
        

    def build(
        self,
        dataset_postprocess: Callable | None = None,
        n_obs_steps: int | None = None,
        action_horizon: int | None = None,
        sample_fps: float | None = None,
        use_relative_action: bool | None = None,
        action_relative_to_pose: Dict[str, str] | None = None,
        long_horizon_training: bool = False,
        ignore_feature_keys: List[str] | None = None,
    ):
        from policy_learning.dataset.lerobot_dataset_training import LeRobotMultiDataset
        # TODO: We have a strong assumption here that the dataset postprocess is the same for all datasets,
        # The postprocessing is applied in the LeRobotMultiDataset class, after doing the potential remapping and feature filling / discarding.
        # TODO: We should support different postprocess for different datasets.
        datasets_instances = []
        for dataset_config in self.datasets:
            dataset_instance = dataset_config.build(
                dataset_postprocess=dataset_postprocess,
                n_obs_steps=n_obs_steps,
                action_horizon=action_horizon,
                sample_fps=sample_fps,
                use_relative_action=use_relative_action,
                action_relative_to_pose=action_relative_to_pose,
                long_horizon_training=long_horizon_training,
                ignore_feature_keys=ignore_feature_keys,
            )
            datasets_instances.append(dataset_instance)
        return LeRobotMultiDataset(
            datasets=datasets_instances,
            select_stats_from_datasets=self.select_stats_from_datasets,
            uncommon_feature_handling=self.uncommon_feature_handling,
            percentile_mixing_method=self.percentile_mixing_method,
            dataset_sampling_weights=self.dataset_sampling_weights,
            balance_dataset_weights=self.balance_dataset_weights,
            ignore_feature_keys=ignore_feature_keys,
            seed=self.seed,
        )
        
# @BaseDatasetConfig.register_subclass("train_mimic")
# @dataclass(frozen=True)
# class TrainMimicDatasetConfig(BaseDatasetConfig):
#     """
#     Configuration for RoboMimic/MimicGen datasets.
#     """

    # # Dataset paths and splits
    # data_path: str = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    # video_path: str = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    # splits: Dict[str, str] = field(default_factory=lambda: {"train": "0:10"})

    # # Video configuration
    # fps: int = 20
    # video_backend: str = "decord"
    # cache_frame_size: Optional[tuple[int, int]] = None
    # cache_video_workers: int = 4

    # # Image augmentation
    # image_transforms: ImageAugmentationsConfig = field(
    #     default_factory=ImageAugmentationsConfig
    # )

    # # Feature configuration
    # features: Dict[str, Dict] = field(default_factory=dict)

    # def build(
    #     self,
    #     dataset_postprocess: Callable | None = None,
    #     n_obs_steps: int | None = None,
    #     action_horizon: int | None = None,
    #     sample_fps: float | None = None,
    #     use_relative_action: bool | None = None,
    #     pi0: bool = False,
    #     action_relative_to_pose: Dict[str, str] | None = None,
    # ):
    #     from robot_learning.dataset.mimic_dataset import MimicDataset
    #     from robot_common.utils.torchvision_util import ImageTransforms

    #     image_augmentation = ImageTransforms(self.image_transforms)

    #     return MimicDataset(
    #         repo_id=self.repo_id,
    #         root=self.root,
    #         data_path=self.data_path,
    #         video_path=self.video_path,
    #         splits=self.splits,
    #         fps=self.fps,
    #         image_augmentation=image_augmentation,
    #         dataset_postprocess=dataset_postprocess,
    #         n_obs_steps=n_obs_steps,
    #         action_horizon=action_horizon,
    #         sample_fps=sample_fps,
    #         use_relative_action=use_relative_action,
    #         pi0=pi0,
    #         action_relative_to_pose=action_relative_to_pose,
    #         video_backend=self.video_backend,
    #         cache_frame_size=self.cache_frame_size,
    #         cache_video_workers=self.cache_video_workers,
    #         features=self.features
    #     )
