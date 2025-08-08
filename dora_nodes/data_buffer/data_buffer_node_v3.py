'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-01-18 00:20:08
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-08 14:42:55
FilePath: /rndcode/projects/robot_common/dora_nodes/data_buffer/data_buffer_node_v3.py
Description:
1. Multi-observation ring buffer using new DoraNode convention.
2. Publish the latest frame during recording / latest n steps of frames during policy rollout.

'''

import time
from copy import deepcopy
from tkinter.constants import X
from typing import Any, Dict

import numpy as np
import pyarrow as pa

from robot_common.dora_nodes.base_node import DoraNode, register_callback
from robot_common.robot_setups import RobotSetupConfig
from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
    DataBufferMode,
)


def purge_image_data(frame: dict) -> dict:
    """
    Purge image data from the frame.

    Image data are identified by type (np.ndarray) and size (3 channel, more than 1000)
    TODO: should be moved to the ring buffer class.
    """
    frame_copy = deepcopy(frame)
    for key in list(frame.keys()):
        if isinstance(frame_copy.get(key), np.ndarray) and (
            len(frame_copy[key].shape) == 3 or frame_copy[key].size > 1000
        ):
            frame_copy.pop(key)
    return frame_copy


class DataBufferNodeV3(DoraNode):
    def __init__(self) -> None:
        super().__init__(name="DataBufferNodeV3")

        # ENV variables
        self.data_buffer_mode = DataBufferMode(
            self.get_env("MODE", cast=str, default="data_collection")
        )
        print(f"[data_buffer_node] Data buffer mode: {self.data_buffer_mode}")
        obs_step = self.get_env("OBS_STEP", cast=int, default=1)  # Must be specified for deployment.
        robot_type = self.get_env("ROBOT_TYPE", cast=str, required=True)
        sample_fps = self.get_env("SAMPLE_FPS", cast=float, default=0.0)  # Must be specified now.
        data_retrival_latency = self.get_env("DATA_RETRIVAL_LATENCY", cast=float, default=0.001)

        # ======================Task setup init============================
        # Acquire the task setup config.
        try:
            task_setup_config: RobotSetupConfig = RobotSetupConfig.get_task_config(robot_type)
        except ValueError as e:
            raise ValueError(
                f"Invalid robot type: {robot_type}, is this robot type a valid choice registered in the task setup config?"
            ) from e

        # Configuration depending on mode
        self.record_episode_start: bool = False
        if self.data_buffer_mode == DataBufferMode.DATA_COLLECTION:
            buffer_action = True
            # Sensor features includes action features.
            self.buffer_features = task_setup_config.sensor_features
        elif self.data_buffer_mode == DataBufferMode.POLICY_ROLLOUT:
            assert sample_fps != 0, "Sample FPS must be specified."
            buffer_action = False
            self.buffer_features = task_setup_config.obs_features
        else:
            raise ValueError(f"Invalid data buffer mode: {self.data_buffer_mode}")
        print("--------------------------------")
        print("[data_buffer_node] buffer features: ")
        for key in self.buffer_features.keys():
            print(f"{key} {self.buffer_features[key].shape}.")
        print("--------------------------------")

        self.data_buffer = MultiDataRingBuffer(
            feature=self.buffer_features,
            obs_step=obs_step,  # when used for recording.
            sample_fps=sample_fps,
            redundency_step=2,
            buffer_action=buffer_action,
            data_retrival_latency=data_retrival_latency,
            flatten_data=True,  # Data in the buffer is flattened.
        )

    @register_callback(lambda self: self.buffer_features.keys())
    def on_feature_input(self, event: Dict[str, Any]) -> None:
        # Receive observation / action data.
        dora_id: str = event["id"]
        value = event["value"].to_numpy()
        self.data_buffer.put(key=dora_id, value=value)

    @register_callback("tick")
    def on_tick(self, _event: Dict[str, Any]) -> None:
        # Only publish on tick when recording is active and buffer is full
        if not self.data_buffer.is_buffer_full or not self.record_episode_start:
            return
        frame = self.data_buffer.get_last()  # Flattened data
        this_frame_time_us = int(time.time() * 1e6)
        self.send_output(
            "obs_dict",
            pa.array([frame]),
            metadata={"timestamp_us": this_frame_time_us},
        )
        # Optionally publish a purged version for remote sending
        # frame_no_image = purge_image_data(frame)
        # self.send_output(
        #     "obs_dict_remote",
        #     pa.array([frame_no_image]),
        #     metadata={"timestamp_us": this_frame_time_us},
        # )

    @register_callback("replan_trigger")
    def on_replan_trigger(self, _event: Dict[str, Any]) -> None:
        # Takes about 0.003s
        if not self.data_buffer.is_buffer_full:
            print("[obs_buffer_node] !!!!!!Waiting for observation buffer to be full...")
            return
        frame = self.data_buffer.get()
        this_frame_time_us = int(time.time() * 1e6)
        self.send_output(
            "obs_dict",
            pa.array([frame]),
            metadata={"timestamp_us": this_frame_time_us},
        )
        # frame_no_image = purge_image_data(frame)
        # self.send_output(
        #     "obs_dict_remote",
        #     pa.array([frame_no_image]),
        #     metadata={"timestamp_us": this_frame_time_us},
        # )

    @register_callback("episode_status")
    def on_episode_status(self, event: Dict[str, Any]) -> None:
        # Start/stop recording flag
        # Accept both pyarrow scalar and numpy conversions
        try:
            self.record_episode_start = event["value"].to_numpy(zero_copy_only=False)[0]
        except Exception:
            self.record_episode_start = bool(event["value"][0].as_py())

    @register_callback("reset")
    def on_reset(self, _event: Dict[str, Any]) -> None:
        self.record_episode_start = False
        self.data_buffer.reset()


def main() -> None:
    node = DataBufferNodeV3()
    node.run()


if __name__ == "__main__":
    main()
