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

from typing import Optional, Callable, Dict
from dataclasses import dataclass, field
from common.utils.torchvision_util import ImageAugmentationsConfig
import draccus
import abc


@dataclass(frozen=True)
class BaseDatasetConfig(draccus.ChoiceRegistry, abc.ABC):
    repo_id: str = "base_dataset"
    root: Optional[str] = None
    """
    Base class for dataset configs.
    """

    @abc.abstractmethod
    def build(self, **kwargs):
        pass


@dataclass(frozen=True)
class RecordLeRobotDatasetConfig:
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
@dataclass(frozen=True)
class TrainLeRobotDatasetConfig(BaseDatasetConfig):
    episodes: Optional[list[int] | str] = None
    load_labels: list[str] = field(default_factory=lambda: ["smooth", "corrected"])
    # Image augmentation config.
    image_transforms: ImageAugmentationsConfig = field(
        default_factory=ImageAugmentationsConfig
    )
    # === Set in the factory using the training config. ===
    tolerance_s: float = 1e-4
    # === Caching video frames to speed up sampling. ===
    video_backend: str = "decord"  # [decord, cache_all, cache_zarr]
    cache_frame_size: Optional[tuple[int, int]] = None  # TODO: Make it a ratio.
    cache_video_workers: int = 16
    normalize_images: bool = True
    # === Do not change. ===
    load_additional_info: bool = False
    load_prompt: bool = False
    local_files_only: bool = True
    download_videos: bool = False
    use_imagenet_stats: bool = False

    def build(
        self,
        dataset_postprocess: Callable | None = None,
        n_obs_steps: int | None = None,
        action_horizon: int | None = None,
        sample_fps: float | None = None,
        use_relative_action: bool | None = None,
        action_relative_to_pose: Dict[str, str] | None = None,
        long_horizon_training: bool = False,
    ):
        from policy_learning.dataset.lerobot_dataset_training import (
            LeRobotSingleDataset,
        )
        from common.utils.torchvision_util import ImageTransforms

        image_augmentation = ImageTransforms(self.image_transforms)
        return LeRobotSingleDataset(
            repo_id=self.repo_id,
            root=self.root,
            episodes=self.episodes,
            image_augmentation=image_augmentation,
            dataset_postprocess=dataset_postprocess,
            n_obs_steps=n_obs_steps,
            action_horizon=action_horizon,
            sample_fps=sample_fps,
            tolerance_s=self.tolerance_s,
            use_relative_action=use_relative_action,
            action_relative_to_pose=action_relative_to_pose,
            load_additional_info=self.load_additional_info,
            load_prompt=self.load_prompt,
            video_backend=self.video_backend,
            cache_frame_size=self.cache_frame_size,
            cache_video_workers=self.cache_video_workers,
            validity_labels_filter=self.load_labels,  # TODO: Deprecate this.
            normalize_images=self.normalize_images,
            long_horizon_training=long_horizon_training,
        )


@BaseDatasetConfig.register_subclass("train_mimic")
@dataclass(frozen=True)
class TrainMimicDatasetConfig(BaseDatasetConfig):
    """
    Configuration for RoboMimic/MimicGen datasets.
    """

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
    #     from common.utils.torchvision_util import ImageTransforms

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
