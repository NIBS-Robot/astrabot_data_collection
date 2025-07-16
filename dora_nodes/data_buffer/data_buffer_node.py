"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-18 00:20:08
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-24 17:43:35
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/obs_buffer_node.py
Description:
1. Multi-observation ring buffer.
2. Publish the latest frame during recording / latest n steps of frames during policy rollout.

"""

import dora

# import yaml
import os
import time
import pyarrow as pa

# from enum import Enum
from robot_learning.planning.task import RobotSetupConfig
from robot_learning.dora_node.data_buffer.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
    DataBufferMode,
)


def main():
    data_buffer_mode = DataBufferMode(os.getenv("MODE", "data_collection"))
    obs_step = int(os.getenv("OBS_STEP", 1))  # Must be specified for deployment.
    robot_type = str(
        os.getenv("ROBOT_TYPE")
    )  # Must be registered in the task setup config.
    sample_fps = float(os.getenv("SAMPLE_FPS", 0))  # Must be specified now.
    data_retrival_latency = float(
        os.getenv("DATA_RETRIVAL_LATENCY", "0.001")
    )  # Must be specified for deployment.

    assert robot_type is not None, (
        "ROBOT_TYPE must be specified in the environment variable."
    )

    # ======================Task setup init============================
    # Acquire the task setup config.
    try:
        task_setup_config: RobotSetupConfig = RobotSetupConfig.get_task_config(robot_type)
    except ValueError as e:
        raise ValueError(
            f"Invalid robot type: {robot_type}, is this robot type a valid choice registered in the task setup config?"
        ) from e

    # Acquire the sensor features - buffering raw data.
    buffer_features = task_setup_config.sensor_features

    # TODO: Put this inside of the RingBuffer class.
    if data_buffer_mode == DataBufferMode.DATA_COLLECTION:
        record_episode_start = False
        buffer_action = True
        # Add action features to the buffer.
        buffer_features.update(task_setup_config.actions)
    elif data_buffer_mode == DataBufferMode.POLICY_ROLLOUT:
        assert sample_fps != 0, "Sample FPS must be specified."
        buffer_action = False
    else:
        raise ValueError(f"Invalid data buffer mode: {data_buffer_mode}")
    print("[data_buffer_node] sensor features: ", buffer_features)

    data_buffer = MultiDataRingBuffer(
        feature=buffer_features,
        obs_step=obs_step,  # when used for recording.
        sample_fps=sample_fps,
        redundency_step=2,
        buffer_action=buffer_action,
        data_retrival_latency=data_retrival_latency,
        flatten_data=True,  # Data in the buffer is flattened.
    )

    # 2. Publish the buffer
    # print(f"[obs_buffer_node] episode_start: {episode_start}")
    node = dora.Node()
    print("[obs_buffer_node] Spinning...")
    for event in node:
        if event["type"] == "INPUT":
            # Subscribe to data and send to buffer.
            dora_id: str = event["id"]
            if dora_id in buffer_features.keys():
                # print(f"[obs_buffer_node] Received {dora_id} with raw shape: {event['value']}")
                value = event["value"].to_numpy()
                # Print the raw shape of the incoming value
                # print(f"[obs_buffer_node] Received {dora_id} with raw shape: {value.shape}, dtype: {value.dtype}")
                data_buffer.put(key=dora_id, value=value)
            # Publish the buffer.
            # ====================Tick is the sampling timer====================
            # If tick is set, means that this is the record mode that sample from the buffer
            # at a fixed rate.
            elif dora_id == "tick":
                if not data_buffer.is_buffer_full or not record_episode_start:
                    continue
                frame = data_buffer.get_last()  # Flattened data
                node.send_output("obs_dict", pa.array([frame]))
            # ====================Replan trigger====================
            # This is used to sample the latest multi-timestep frames during replan.
            elif dora_id == "replan_trigger":
                # Takes about 0.003s
                # assert not buffer_action, "Buffer action is set."
                # start_time = time.time()
                if not data_buffer.is_buffer_full:
                    print(
                        "[obs_buffer_node] !!!!!!Waiting for observation buffer to be full..."
                    )
                    # for key in shared_obs_buffer.obs_buffers.keys():
                    #     if not shared_obs_buffer.obs_buffers[key].is_buffer_full:
                    #         print(f"[obs_buffer_node] {key} is not full.")
                    continue
                # TODO(siyuan): This is not tested.
                frame = data_buffer.get()
                this_frame_time_us = int(time.time() * 1e6)
                node.send_output(
                    "obs_dict",
                    pa.array([frame]),
                    metadata={"timestamp_us": this_frame_time_us},
                )
                # print(f"[obs_buffer_node] sample obs overhead: {time.time() - start_time}")
            elif dora_id == "episode_status":
                record_episode_start = event["value"][0].as_py()
                # data_buffer.reset()
            elif dora_id == "reset":
                data_buffer.reset()
            elif dora_id == "stop":
                break
    print("[obs_buffer_node] Stopped.")


if __name__ == "__main__":
    main()
