"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 12:18:49
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 10:10:01
FilePath: /code/policy_learning_pipline/robot_learning/dataset/factory.py
Description:
1. Functions to create dataset instances for either training or data collection.
"""

from robot_learning.dataset.dataset_configs import TrainLeRobotDatasetConfig
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset
from robot_learning.training.train_configs import TrainPipelineConfig
from robot_learning.data_collection_dora import RecordPipelineConfig

# from robot_learning.common.constants import IMAGENET_STATS
from pathlib import Path
from datetime import datetime


def make_training_dataset(cfg: TrainPipelineConfig) -> LeRobotSingleDataset:
    """
    Generate  a dataset for training.
    Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """
    if isinstance(cfg.dataset.root, str):
        dataset_config: TrainLeRobotDatasetConfig = cfg.dataset
        # Single dataset training.
        dataset = dataset_config.build(
            dataset_postprocess=cfg.task.data_transform.dataset_postprocessor,
            n_obs_steps=cfg.policy.n_obs_steps,
            action_horizon=cfg.policy.chunk_size,
            sample_fps=cfg.policy.freq,
            use_relative_action=cfg.policy.use_relative_action,
            action_relative_to_pose=cfg.task.robot.action_relative_to_pose,
            long_horizon_training=cfg.policy.long_horizon_training,
        )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
        # dataset = MultiLeRobotDataset(
        #     cfg.dataset.repo_id,
        #     # TODO(aliberts): add proper support for multi dataset
        #     # delta_timestamps=delta_timestamps,
        #     image_transforms=image_transforms,
        #     video_backend=cfg.dataset.video_backend,
        # )
        # logging.info(
        #     "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
        #     f"{pformat(dataset.repo_id_to_index , indent=2)}"
        # )
    return dataset


def make_recording_dataset(cfg: RecordPipelineConfig):
    # lerobot_features = make_lerobot_feature_meta(cfg.task.features)
    repo_id = f"{cfg.task.robot.name}/{cfg.task.name}"
    # print(repo_id)
    if cfg.resume_dir:
        # resuming collection from a existing dataset.
        dataset = LeRobotDatasetManager(
            repo_id=repo_id,
            root=Path(cfg.resume_dir),
            tolerance_s=cfg.dataset.tolerance_s,
            local_files_only=cfg.dataset.local_files_only,
            video_backend=cfg.dataset.video_backend,
            debug_sampling=cfg.dataset.debug_sampling,
            # load_labels=cfg.dataset.load_labels,
        )
        dataset.start_image_writer(num_threads=8, num_processes=0)
    else:
        create_dir = (
            cfg.create_dir
            if cfg.create_dir
            else f"{repo_id.replace('/', '_')}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        dataset = LeRobotDatasetManager.create(
            repo_id=repo_id,
            fps=cfg.dataset.fps,
            root=Path(cfg.output_root) / create_dir,
            task_setup=cfg.task,
            video_backend=cfg.dataset.video_backend,
            image_writer_threads=8,  # TODO: Use the number of cameras.
            image_writer_processes=0,
            use_videos=cfg.dataset.use_videos,
            tolerance_s=cfg.dataset.tolerance_s,
        )
        # print("[Dataset] Created dataset at: ", dataset.meta.root)
    return dataset
