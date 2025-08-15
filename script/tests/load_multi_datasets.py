'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-09 22:40:35
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-15 20:14:03
FilePath: /rndcode/projects/policy_learning/script/tests/load_multi_datasets.py
Description: 

'''
# import argparse
import logging
from robot_common.utils.utils_fn import init_logging
from pathlib import Path
from robot_common.dataset.dataset_configs import (
    TrainLeRobotDatasetConfig,
    TrainLeRobotMultiDatasetConfig, 
)
from policy_learning.policy import PreTrainedConfig
# from policy_learning.policy.factory import make_training_policy
from robot_common.robot_setups.xarm.xarm_setup_configs import XarmDualSetupConfig
from robot_common.robot_setups.xarm.xarm_data_configs import XarmDualPoints4DataCfg
# from policy_learning.policy.smolvla.smolvla_config import SmolVLAConfig
from torch.utils.data import DataLoader
from policy_learning.training.collate.dataset_collate_fn import PromptAsListCollator

def main():
    dataset_roots = [
        "data/multi_dataset/zipping_bag",
        "data/multi_dataset/packing_stage1_250805"
    ]
    pretrained_path = Path(
        "/scratch/hsy/rndcode/data/069999/pretrained_model"
    )
    policy_config = PreTrainedConfig.from_pretrained(
        pretrained_path, 
        # Test cli overrides here.
        cli_overrides=[
            "--freeze_vision_encoder=true",
            "--train_expert_only=true",
            "--train_state_proj=true"
        ],
    )

    # Make datasets
    robot_setup_config = XarmDualSetupConfig(
        data_transform=XarmDualPoints4DataCfg(),
        ignore_feature_keys=["observation_images_left_eye"],
    )

    dataset_config = TrainLeRobotMultiDatasetConfig(
        datasets = [TrainLeRobotDatasetConfig(root=root) for root in dataset_roots],
        # select_stats_from_datasets=[0,1],
        load_additional_info=True,
        load_padding_mask=True,
        load_prompt=True,
        uncommon_feature_handling='fill',
    )

    training_dataset = dataset_config.build(
        robot_setup_config=robot_setup_config,
        policy_config=policy_config,
        long_horizon_training=True,
    )
    print("training_dataset.num_frames", training_dataset.num_frames)
    # Traverse the dataset.
    dataloader = DataLoader(
        training_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=2,
        collate_fn=PromptAsListCollator(),
    )
    for i, batch in enumerate(dataloader):
        print(f"getting item #{i}")
        print(batch["observation_images_chest_padding_mask"])
        print(batch["action_is_pad"])
    
    return


if __name__ == "__main__":
    init_logging(level=logging.INFO)
    main()