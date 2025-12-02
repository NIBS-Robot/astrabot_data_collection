import torch
from robot_common.constants import (
    OBS_STATE_POSE,
    OBS_STATE_GRIPPER,
    ACTION,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
)
from robot_common.robot_setups.xarm.xarm_data_configs import XarmDualMutualRelativePoseDataCfg



def test_xarm_mutual_pose_config():
    config = XarmDualMutualRelativePoseDataCfg()
    
    dummy_batched_dataset_data = {
        f"{OBS_STATE_POSE}_{LEFT_SUFFIX}": torch.randn(5, 2, 9),
        f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": torch.randn(5, 2, 9),
        f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}": torch.randn(1, 2, 1),
        f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}": torch.randn(1, 2, 1),
        # f"{ACTION}_{LEFT_SUFFIX}": torch.randn(50, 9),
        # f"{ACTION}_{RIGHT_SUFFIX}": torch.randn(50, 9),
    }
    
    transformed_dataset_data = config.dataset_postprocessor(dummy_batched_dataset_data)
    print("Batched dataset data:")
    for key, value in transformed_dataset_data.items():
        print(f"{key}: {value.shape}")
    
    
    dummy_unbatched_dataset_data = {
        f"{OBS_STATE_POSE}_{LEFT_SUFFIX}": torch.randn(2, 9),
        f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": torch.randn(2, 9),
        f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}": torch.randn(2, 1),
        f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}": torch.randn(2, 1),
        # f"{ACTION}_{LEFT_SUFFIX}": torch.randn(50, 9),
        # f"{ACTION}_{RIGHT_SUFFIX}": torch.randn(50, 9),
    }
    
    transformed_dataset_data = config.dataset_postprocessor(dummy_unbatched_dataset_data)
    print("Unbatched dataset data:")
    for key, value in transformed_dataset_data.items():
        print(f"{key}: {value.shape}")


if __name__ == "__main__":
    test_xarm_mutual_pose_config()