'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-09-05 11:03:54
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-09-05 21:26:47
FilePath: /rndcode/projects/policy_learning/script/train_accelerate_v2.py
Description:
CUDA_VISIBLE_DEVICES=1 accelerate launch --num_processes=1 \
projects/policy_learning/script/train_accelerate_v2.py \
--steps 200000 \
--policy diffpo_dit \
--use_relative_action \
--torch_compile \
--use_ema \
--dataset data/packing_lerobot/long_horizon_stage2/packing_stage1_250805 data/packing_lerobot/long_horizon_stage2/packing_stage1_250806 \
--long_horizon_training \
--robot_setup xarm_dual \
--ignore_feature_keys observation_images_left_eye \
--wandb_project debug_trainer_v2 \
--job_name debug \
--dataloader_batch_size 4 \
--dataloader_num_workers 4
'''
# import draccus
import torch
import argparse
from pathlib import Path
# from typing import Any, List, Optional, Dict
from robot_common.dataset.dataset_configs import (
    TrainLeRobotDatasetConfig,
    TrainLeRobotMultiDatasetConfig, 
)
from policy_learning.policy import PreTrainedConfig
from robot_common.utils.utils_fn import init_logging, parse_cli_overrides
from robot_common.robot_setups.robot_setup_configs import (
    RobotSetupConfig,
    DataTransformConfig,
)
from policy_learning.training.trainers import AccelerateTrainer
from policy_learning.training.train_configs import TrainPipelineConfig


def parse_training_args() -> tuple[argparse.Namespace, list[str]]:
    arg_parser = argparse.ArgumentParser()
    # You should either provide a policy_type or a resume_path or a pretrained_path
    arg_parser.add_argument("--policy", type=str, default=None)
    arg_parser.add_argument("--resume_path", type=str, default=None)
    arg_parser.add_argument("--pretrained_path", type=str, default=None)
    arg_parser.add_argument("--use_relative_action", action="store_true", default=False)
    arg_parser.add_argument("--reset_normalizer", action="store_true", default=False)
    arg_parser.add_argument("--torch_compile", action="store_true", default=False)
    arg_parser.add_argument("--use_ema", action="store_true", default=False)

    arg_parser.add_argument("--use_fsdp", action="store_true", default=False)
    arg_parser.add_argument("--mixed_precision", type=str, default=None)

    arg_parser.add_argument("--dataset", type=str, nargs="+", required=True)
    arg_parser.add_argument("--dataset_sampling_weights", type=float, nargs="+", default=None)
    arg_parser.add_argument("--balance_dataset_weights", action="store_true", default=False)
    arg_parser.add_argument("--long_horizon_training", action="store_true", default=False)
    arg_parser.add_argument("--load_prompt", action="store_true", default=False)
    arg_parser.add_argument("--load_additional_info", action="store_true", default=False)
    arg_parser.add_argument("--load_padding_mask", action="store_true", default=False)
    arg_parser.add_argument("--skill_id_filter", type=str, nargs="+", default=None)

    arg_parser.add_argument("--dataloader_global_batch_size", type=int, default=None)
    arg_parser.add_argument("--dataloader_batch_size", type=int, default=None)
    arg_parser.add_argument("--dataloader_num_workers", type=int, default=4)
    arg_parser.add_argument("--dataloader_collate_fn", type=str, default=None)

    arg_parser.add_argument("--robot_setup", type=str, required=True)
    arg_parser.add_argument("--data_transform_override", type=str, default=None)
    arg_parser.add_argument("--ignore_feature_keys", type=str, nargs="+", default=None)
    
    arg_parser.add_argument("--wandb_project", type=str, default=None)
    arg_parser.add_argument("--job_name", type=str, default=None)
    arg_parser.add_argument("--steps", type=int, default=200_000)
    args, _unknown = arg_parser.parse_known_args()
    return args, _unknown


def main():
    args, _unknown = parse_training_args()

    assert args.policy is not None or args.resume_path is not None or args.pretrained_path is not None, \
        "You should either provide a `policy` or a `resume_path` or a `pretrained_path`"

    # Parse CLI overrides for provided namespaces
    cli_overrides = parse_cli_overrides(["policy"], _unknown)

    # Build the policy config.
    # # TODO: Handle CLI overrides if starts with `--policy.`, e.g. `--policy.use_relative_action`
    # Parse them into a dictionary named policy_cli_overrides.
    if args.policy is not None:
        policy_config_class: type[PreTrainedConfig] = PreTrainedConfig.get_choice_class(args.policy)

        policy_cfg = policy_config_class(**cli_overrides["policy"])
        policy_cfg.use_relative_action = args.use_relative_action
        if args.mixed_precision is not None:
            policy_cfg.mixed_precision = args.mixed_precision
            policy_cfg.use_amp = args.mixed_precision != "no"
        # Apply simple overrides onto policy config if attributes exist
        # for k, v in cli_overrides.get("policy", {}).items():
        #     # Only apply top-level keys safely; nested keys can be handled in config loader if needed
        #     if hasattr(policy_cfg, k) and not isinstance(v, dict):
        #         setattr(policy_cfg, k, v)
        checkpoint_path = None
    elif args.resume_path is not None:
        # Pointing to `checkpoint_path/pretrained_model/train_config.json`.
        policy_path = Path(args.resume_path).parent  # checkpoint_path/pretrained_model/
        policy_cfg = PreTrainedConfig.from_pretrained(
            args.resume_path,
            cli_overrides=cli_overrides["policy"])
        policy_cfg.pretrained_path = args.resume_path
        checkpoint_path = policy_path.parent  # checkpoint_path/
    elif args.pretrained_path is not None:
        policy_cfg = PreTrainedConfig.from_pretrained(args.pretrained_path, cli_overrides=cli_overrides["policy"])
        policy_cfg.pretrained_path = args.pretrained_path
        checkpoint_path = None

    # Build the robot_setup config.
    robot_setup_cfg = RobotSetupConfig.get_task_config(args.robot_setup)
    if args.data_transform_override is not None:
        data_transform_override = DataTransformConfig.get_choice_class(args.data_transform_override)
        data_transform_override = data_transform_override()
        robot_setup_cfg.data_transform = data_transform_override
    if args.ignore_feature_keys is not None:
        robot_setup_cfg.ignore_feature_keys = args.ignore_feature_keys

    # Dataset config.
    # TODO: Handle CLI overrides if starts with `--dataset.`, e.g. `--dataset.root`
    # TODO: Parse them into a dictionary named dataset_cli_overrides.
    dataset_paths = args.dataset
    load_additional_info = args.load_additional_info
    load_padding_mask = args.load_padding_mask
    load_prompt = args.load_prompt
    if len(dataset_paths) == 1:
        dataset_cfg = TrainLeRobotDatasetConfig(
            root=dataset_paths[0],
            load_additional_info=load_additional_info,
            # load_padding_mask=load_padding_mask,
            load_prompt=load_prompt,
        )
    else:
        dataset_cfg = TrainLeRobotMultiDatasetConfig(
            datasets=[TrainLeRobotDatasetConfig(root=path) for path in dataset_paths],
            load_padding_mask=load_padding_mask,
            load_prompt=load_prompt,
            load_additional_info=load_additional_info,
            skill_id_filter=args.skill_id_filter,
            dataset_sampling_weights=args.dataset_sampling_weights,
            balance_dataset_weights=args.balance_dataset_weights,
        )

    train_cfg = TrainPipelineConfig(
        dataset=dataset_cfg,
        robot_setup=robot_setup_cfg,
        policy=policy_cfg,
        torch_compile=args.torch_compile,
        job_name=args.job_name,
        resume=args.resume_path is not None,
        reset_normalizer=args.reset_normalizer,
        long_horizon_training=args.long_horizon_training,
        steps=args.steps,
    )
    train_cfg.checkpoint_path = checkpoint_path
    train_cfg.ema.use_ema = args.use_ema
    train_cfg.wandb.project = args.wandb_project

    assert args.dataloader_batch_size is not None or args.dataloader_global_batch_size is not None, \
        "Either dataloader_batch_size or dataloader_global_batch_size must be set."
    train_cfg.dataloader.batch_size = args.dataloader_batch_size
    train_cfg.dataloader.global_batch_size = args.dataloader_global_batch_size

    train_cfg.dataloader.num_workers = args.dataloader_num_workers
    train_cfg.dataloader.collate_fn = args.dataloader_collate_fn
    train_cfg.fsdp.enable = args.use_fsdp

    # Start training.
    train_cfg.validate(parse_args=False)
    trainer = AccelerateTrainer(train_cfg)
    try:
        trainer.train()
    finally:
        # Properly clean up distributed environment to prevent resource leak warnings
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    init_logging()
    main()