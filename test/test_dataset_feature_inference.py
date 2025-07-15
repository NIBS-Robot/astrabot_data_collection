"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-03-20 18:56:16
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-25 15:48:38
FilePath: /code/policy_learning_pipline/robot_learning/deployment/test/test_dataset_feature_inference.py
Description:
"""
from robot_learning.deployment.deploy_configs import DeployPipelineConfig
from robot_learning.deployment.common.deploy_policy import DeployPolicyWrapper
from robot_learning.utils.utils import init_logging
# from robot_learning.utils.test_utils import init_dummy_features
# from robot_learning.utils.pytorch_util import dict_apply
# import draccus
import torch
from matplotlib import pyplot as plt
# import numpy as np


if __name__ == "__main__":
    init_logging()
    cfg = DeployPipelineConfig(
        pretrained_policy_path="/media/hsy/t7-hsy/test_model/pi0/frezvision_100k/pretrained_model",
        prompt="Make a coffee: place the cup, open the coffee machine, place the capsule and close the lid.",
        n_action_steps=25,
    )
    deploy_policy = DeployPolicyWrapper(cfg)
    # pi0_policy = deploy_policy.policy

    # load the tensors from a folder
    batch = {}
    data_dir = "/media/hsy/t7-hsy/tensor"
    for key in cfg.pretrained_policy.input_features:
        batch[key] = torch.load(f"{data_dir}/{key}.pt")[[-1], ...]
        # if "images" in key:
        #     image = batch[key][0, 0, ...] * 255.0
        #     image = image.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        #     plt.imshow(image)
        #     plt.show()
    # batch["task"] = ["Make me a cup of coffee: place the cup, open the coffee machine, place the capsule inside of the coffee machine and close the lid."]

    batch["task"] = [
        "Make a cup of coffee: place the cup, open the coffee machine, place the capsule inside of the coffee machine and close the lid."
    ]
    action_pred = deploy_policy.pred_test(batch)
    action_pred = action_pred
    # action_pred is a tensor of shape (1, 25, 10)

    # pplot the action_pred[0, :, 0:3] in 3d:
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(action_pred[:, 0], action_pred[:, 1], action_pred[:, 2])
    # Let the scale be the same for all axes
    # ax.set_xlim(0.0, 500.0)
    # ax.set_ylim(-300.0, 300.0)
    # ax.set_zlim(0.0, 500.0)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    plt.show()
