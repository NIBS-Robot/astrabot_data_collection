"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-02-26 15:19:52
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-02-26 15:23:15
FilePath: /code/policy_learning_pipline/robot_learning/deployment/script/test_policy_loading.py
Description:
"""

import yaml
# import hydra
from robot_common.robot_setups.xarm_wsg.xarm_inference_wrapper import XarmInferenceWrapper

ckpt_path = "/media/hsy/t7-hsy/test_model/coffee demos/800/checkpoints/latest.ckpt"
# Get the inference wrapper class for specific robot.
sensor_config = "/home/hsy/workspace/code/policy_learning_pipline/robot_learning/deployment/config/xarm_wsg_features.yaml"
sensor_config = yaml.safe_load(open(sensor_config, "r"))
# Get the inference wrapper class for specific robot.
sensor_shape_meta = sensor_config["features"]
inference_policy_wrapper: XarmInferenceWrapper = XarmInferenceWrapper(
    sensor_shape_meta=sensor_shape_meta, device="cuda:0"  # read actual sensor shape.
)
# Explicitly load the model.
inference_policy_wrapper.load_model(ckpt_path)
