'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-09 22:40:35
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-10 18:04:42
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
# from policy_learning.policy.smolvla.smolvla_config import SmolVLAConfig


def main():
    dataset_roots = [
        "data/packing_stage1_250805",
        # "data/packing_stage1_250806",
    ]
    pretrained_path = Path("data/smolvla_pt/200000/pretrained_model")
    cfg = PreTrainedConfig.from_pretrained(
        pretrained_path, 
        cli_overrides=["--freeze_vision_encoder=true", "--train_expert_only=true", "--train_state_proj=true"],
    )
    device = "cuda:0"


    # Make datasets
    robot_setup = XarmDualSetupConfig(
        ignore_feature_keys=[
            "observation_states_joint_angle_right",
            "observation_states_joint_angle_left",
            "observation_images_left_eye",
            "observation_images_chest",
            # "observation_images_right_eye_masks"
        ]
    )
    
    dataset_config = TrainLeRobotMultiDatasetConfig(
        datasets = [TrainLeRobotDatasetConfig(root=root,episodes=[0, 2]) for root in dataset_roots],
        # select_stats_from_datasets=[0,1],
        load_additional_info=False,
        load_prompt=True,
        uncommon_feature_handling='discard',
    )

    pretrained_path = Path(pretrained_path)
    # pretrained_config_path = pretrained_path / "config.json"
    # cfg: SmolVLAConfig = PreTrainedConfig.from_pretrained(pretrained_path)
    cfg.pretrained_path = pretrained_path

    training_dataset = dataset_config.build(
        dataset_postprocess=robot_setup.data_transform.dataset_postprocessor,
        n_obs_steps=cfg.n_obs_steps,
        action_horizon=cfg.chunk_size,
        sample_fps=cfg.freq,
        use_relative_action=cfg.use_relative_action,
        action_relative_to_pose=robot_setup.robot.action_relative_to_pose,
        long_horizon_training=True,
        ignore_feature_keys=robot_setup.ignore_feature_keys,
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