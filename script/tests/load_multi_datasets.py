'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-09 22:40:35
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-15 03:13:12
FilePath: /rndcode/projects/policy_learning/script/tests/load_multi_datasets.py
Description: 

'''
import argparse
from robot_common.utils.utils_fn import init_logging
from pathlib import Path
from robot_common.dataset.dataset_configs import (
    TrainLeRobotDatasetConfig,
    TrainLeRobotMultiDatasetConfig, 
)
from policy_learning.policy import PreTrainedConfig
from policy_learning.policy.factory import make_training_policy
from robot_common.robot_setups.xarm.xarm_setup_configs import XarmDualSetupConfig
from robot_common.robot_setups.xarm.xarm_data_configs import XarmDualPoints4DataCfg
# from policy_learning.policy.smolvla.smolvla_config import SmolVLAConfig


def main():
    dataset_roots = [
        "/scratch/hsy/rndcode/data/packing_stage1_250805",
        # "data/packing_stage1_250806",
    ]
    pretrained_path = Path("/scratch/hsy/rndcode/data/069999/pretrained_model")
    policy_config = PreTrainedConfig.from_pretrained(
        pretrained_path, 
        cli_overrides=["--freeze_vision_encoder=true", "--train_expert_only=true", "--train_state_proj=true"],
    )
    # device = "cuda:0"


    # # Make datasets
    robot_setup_config = XarmDualSetupConfig(
        data_transform=XarmDualPoints4DataCfg()
    )
    
    dataset_config = TrainLeRobotMultiDatasetConfig(
        datasets = [TrainLeRobotDatasetConfig(root=root) for root in dataset_roots],
        # select_stats_from_datasets=[0,1],
        load_additional_info=False,
        load_prompt=True,
        uncommon_feature_handling='discard',
    )

    training_dataset = dataset_config.build(
        robot_setup_config=robot_setup_config,
        policy_config=policy_config,
        long_horizon_training=True,
    )
    print("training_dataset.num_frames", training_dataset.num_frames)
    # Traverse the dataset.
    for i in range(training_dataset.num_frames):
        print(f"getting item #{i}")
        _ = training_dataset[i]
    
    return


if __name__ == "__main__":
    init_logging()
    main()