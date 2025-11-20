"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-04 14:37:38
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-20 13:37:33
FilePath: /rndcode/projects/robot_data_collection/node/umi/umi_data_replayer_node.py
Description:

"""

import os
import numpy as np
import pandas as pd
import pyarrow as pa
from dora import Node
from robot_common.utils.transform_util import Transform
from robot_data_collection.umi.common.lakefs_utils import (
    DatasetManager,
    DatasetManagerCfg,
)

# read environment variables
lakefs_root_path = str(os.getenv("LAKEFS_ROOT_PATH"))
rel_data_dir = str(os.getenv("REL_DATA_DIR"))
episode_id = int(os.getenv("EPISODE_ID"))

# download the dataset
dataset_manager = DatasetManager(
    cfg=DatasetManagerCfg(
        dataset_root=lakefs_root_path,
    )
)
downloaded_data_dir = dataset_manager.get_dataset(rel_data_dir)

# read action left and right
parquet_file = sorted(list(downloaded_data_dir.rglob("*.parquet")))[episode_id]
df = pd.read_parquet(parquet_file, columns=["action_left", "action_right"])
action_left = np.stack(df["action_left"].values)
action_right = np.stack(df["action_right"].values)

# convert the action left and right to robot action
left_gripper, right_gripper = action_left[:, -1:], action_right[:, -1:]
left_action, right_action = action_left[:, :9], action_right[:, :9]

action_left_tf = Transform.convert(
    action_left,
    from_rep="rotation_6d",
    to_rep="euler",
    seq="ZYX",
    degrees=False,
    euler_in_rpy=True,
)
action_right_tf = Transform.convert(
    action_right,
    from_rep="rotation_6d",
    to_rep="euler",
    seq="ZYX",
    degrees=False,
    euler_in_rpy=True,
)

robot_actions_left = np.concatenate([action_left_tf, left_gripper], axis=1)
robot_actions_right = np.concatenate([action_right_tf, right_gripper], axis=1)


def main():
    node = Node()
    action_index = 0
    total_actions = len(robot_actions_left)
    started = False

    for event in node:
        if event["type"] == "INPUT":
            # Exit with ESC key
            if event["id"] == "stop":
                print("Stop signal received - exiting program")
                break

            # Toggle replay with space key
            if event["id"] == "replay_toggle":
                started = not started
                if started:
                    print(
                        f"Replay started! Ready to send {total_actions} actions from index {action_index}"
                    )
                else:
                    print("Replay paused")

            # Reset to first frame with Shift+R
            if event["id"] == "reset":
                action_index = 0
                started = False
                print(f"Reset to first frame. Ready to replay {total_actions} actions")

            # Send actions when ticking and started
            if event["id"] == "tick" and started:
                if action_index < total_actions:
                    action_left = robot_actions_left[action_index]
                    node.send_output(
                        "action_left",
                        pa.array(action_left),
                        metadata={"is_valid": True},
                    )
                    action_right = robot_actions_right[action_index]
                    node.send_output(
                        "action_right",
                        pa.array(action_right),
                        metadata={"is_valid": True},
                    )
                    print(f"Sent action {action_index + 1}/{total_actions}")
                    action_index += 1
                else:
                    print(
                        f"All {total_actions} actions have been sent. Press Space to restart or Shift+R to reset."
                    )
                    started = False


if __name__ == "__main__":
    main()
