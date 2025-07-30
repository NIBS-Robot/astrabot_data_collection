'''
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-02-21 11:36:40
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-20 16:14:52
FilePath: /code/policy_learning_pipline/robot_learning/deployment/test/test_load_checkpoint.py
Description: Script to test if a checkpoint can be loaded correctly
'''
import os
# import time
# import math
# from typing import List, Dict
# import numpy as np
import yaml
# import torch
from robot_common.robot_setups.base_inference_wrapper import BaseInferenceWrapper
# import dora
# import pyarrow as pa
import hydra
# from pathlib import Path


def test_load_checkpoint(
    ckpt_path: str = "/home/hsy/test_model/2025.02.18/reach_object/latest.ckpt",
    config_path: str = "/home/hsy/workspace/code/policy_learning_pipline/robot_learning/deployment/config/xarm_wsg_features_mask.yaml",
    device: str = "cuda:0"
):
    print(f"Testing checkpoint loading from: {ckpt_path}")

    # Check if files exist
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    try:
        # Load sensor config
        print("Loading sensor config...")
        sensor_config = yaml.safe_load(open(config_path, 'r'))
        sensor_shape_meta = sensor_config["features"]

        # Initialize inference wrapper
        print("Initializing inference wrapper...")
        inference_policy_wrapper_cls = hydra.utils.get_class(
            "robot_learning.robot.xarm_wsg.xarm_inference_wrapper_reach.XarmInferenceWrapper"
        )
        inference_policy_wrapper: BaseInferenceWrapper = inference_policy_wrapper_cls(
            sensor_shape_meta=sensor_shape_meta,
            device=device
        )

        # Load the model
        print("Loading model checkpoint...")
        inference_policy_wrapper.load_model(ckpt_path)

    except Exception as e:
        print(f"Error loading checkpoint: {str(e)}")
        raise


if __name__ == "__main__":
    try:
        test_load_checkpoint()
        print("Checkpoint loading test completed successfully!")

    except Exception as e:
        print(f"Test failed with error: {str(e)}")
        exit(1)