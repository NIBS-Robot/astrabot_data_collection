"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-03-20 16:02:40
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-20 16:20:21
FilePath: /code/policy_learning_pipline/robot_learning/deployment/test/test_deploy_model.py
Description:
"""

from robot_learning.deployment.deploy_configs import DeployPipelineConfig
from robot_learning.deployment.common.deploy_policy import DeployPolicyWrapper
from robot_learning.utils.utils import init_logging
from robot_learning.utils.test_utils import init_dummy_features
# from robot_learning.utils.pytorch_util import dict_apply
# import draccus


if __name__ == "__main__":
    """ """
    init_logging()
    cfg = DeployPipelineConfig(
        pretrained_policy_path="/media/hsy/t7-hsy/test_model/pi0/checkpoints/100000/pretrained_model",
        prompt="Make a coffee: place the cup, open the coffee machine, place the capsule and close the lid.",
        n_action_steps=25,
    )
    deploy_policy = DeployPolicyWrapper(cfg)
    # deploy_policy.predict_action(batch)

    feature_meta = {
        "observation_images_d455": {
            "shape": [3, 480, 640],
            "dtype": "video",
        },
        "observation_images_gopro": {
            "shape": [3, 480, 640],
            "dtype": "video",
        },
        "observation_states_ee_pose": {
            "shape": [9],
            "dtype": "float32",
            "rep": "rotation_6d",
        },
        "observation_states_joint_angle": {
            "shape": [7],
            "dtype": "float32",
        },
        "observation_states_gripper_position": {
            "shape": [1],
            "dtype": "float32",
        },
    }
    batch = init_dummy_features(feature_meta, is_tensor=False, batch_size=1, steps=1)
    for key, tensor in batch.items():
        batch[key] = batch[key].flatten()
    action = deploy_policy.predict_action(batch)
    print(action)
