

import os
import time
import yaml
from typing import Dict, Callable, Optional, Any, List

import dora
import numpy as np
import pyarrow as pa

from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import MultiDataRingBuffer
from robot_common.constants import ACTION, OBS_PREFIX
from robot_common.utils.transform_util import Transform


class AstrabotObsNode:
    """
    Astrabot observation node, 
    responsible for handling observation data buffer, 
    conversion and distribution
    """
    DEFAULT_OBS_STEP = 2
    DEFAULT_SAMPLE_FPS = 0
    DEFAULT_DATA_RETRIEVAL_LATENCY = 0.001
    REDUNDANCY_STEP = 2

    def __init__(self):
        self.dataset_config_path = str(os.getenv("DATASET_CONFIG"))
        if not os.path.exists(self.dataset_config_path):
            raise FileNotFoundError(f"Dataset config not found: {self.dataset_config_path}")
            
        try:
            with open(self.dataset_config_path, "r") as f:
                self.dataset_config = yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to load dataset config: {e}")
        
        self.obs_step = int(os.getenv("OBS_STEP", str(self.DEFAULT_OBS_STEP)))
        self.sample_fps = float(os.getenv("SAMPLE_FPS", str(self.DEFAULT_SAMPLE_FPS)))
        self.data_retrieval_latency = float(os.getenv("DATA_RETRIVAL_LATENCY", str(self.DEFAULT_DATA_RETRIEVAL_LATENCY)))
        self.buffer_action = self.sample_fps == 0

        self.features = self.dataset_config["features"]
        self.buffer_features, self.keys_to_convert = self._parse_buffer_features()
        if self.sample_fps == 0:
            self.sample_fps = self.dataset_config["fps"]
            self.episode_start = False
        else:
            self.episode_start = True

        self.node: Optional[dora.Node] = None
        self.shared_obs_buffer: Optional[MultiDataRingBuffer] = None
        self.teleop_interference = False
        
        self.input_handlers: Dict[str, Callable] = {
            "tick": self._handle_tick,
            "episode_status": self._handle_episode_status,
            "reset": self._handle_reset,
            "stop": self._handle_stop,
        }


    def setup(self) -> None:
        """Initialize observation buffer and node"""
        try:
            self.shared_obs_buffer = MultiDataRingBuffer(
                feature=self.buffer_features,
                obs_step=self.obs_step,
                sample_fps=self.sample_fps,
                redundency_step=self.REDUNDANCY_STEP,
                buffer_action=self.buffer_action,
                data_retrival_latency=self.data_retrieval_latency,
                flatten_data=True,
            )

            self.node = dora.Node()
            self._log("node was initialized")

        except Exception as e:
            self._log(f"Setup failed: {e}", "error")
            raise


    def _log(self, message: str, level: str = "info") -> None:
        formatted_msg = f"[AstrabotObsNode] {message}"
        print(formatted_msg)


    def _parse_buffer_features(self) -> tuple[Dict[str, Any], List[str]]:
        buffer_features = {}
        keys_to_convert = []
        filter_prefixes = (OBS_PREFIX,)

        if self.buffer_action:
            filter_prefixes = filter_prefixes + (ACTION,)

        try:
            for key in self.features.keys():
                if key in self.features and key.startswith(filter_prefixes):
                    buffer_features[key] = self.features[key].copy()
                    if "raw_shape" in buffer_features[key]:
                        buffer_features[key]["shape"] = buffer_features[key]["raw_shape"]
                        del buffer_features[key]["raw_shape"]
                        keys_to_convert.append(key)
                    if key == "observation_depth":
                        buffer_features[key]["dtype"] = "float32"
                        buffer_features[key]["units"] = "meters"

        except Exception as e:
            self._log(f"Error parsing buffer features: {e}", "error")
            raise

        return buffer_features, keys_to_convert


    def _handle_observation(self, dora_id: str, value: np.ndarray) -> None:
        try:
            self.shared_obs_buffer.put(key=dora_id, value=value)
        except Exception as e:
            self._log(f"Error handling observation {dora_id}: {e}", "error")


    def _handle_tick(self, event: Any = None) -> None:
        try:
            # assert self.buffer_action, "Buffer action is not set."
            if not (self.shared_obs_buffer.is_buffer_full and self.episode_start):
                return
            frame = self.shared_obs_buffer.get_last()

            if frame is None:
                return

            frame = self._convert_frame_transforms(frame)
            self.node.send_output("obs_dict", pa.array([frame]))

        except Exception as e:
            self._log(f"Error handling tick: {e}", "error")


    def _convert_frame_transforms(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        try:
            for key in self.keys_to_convert:
                if key not in frame:
                    continue

                gripper = frame[key][..., 6:]
                pose_converted = Transform.convert(
                    frame[key][..., :6],
                    from_rep="euler",
                    to_rep="rotation_6d",
                    seq="ZYX",
                    degrees=False,
                    euler_in_rpy=True,
                )
                key_converted = np.concatenate(
                    [pose_converted, gripper], axis=-1, dtype=np.float32
                )
                frame[key] = key_converted

            return frame

        except Exception as e:
            self._log(f"Error converting frame transforms: {e}", "error")
            raise


    def _handle_episode_status(self, event: Any) -> None:
        self.episode_start = event["value"][0].as_py()
        self.shared_obs_buffer.reset()


    def _handle_reset(self, event: Any = None) -> None:
        try:
            self.shared_obs_buffer.reset()
            self._log("reset observation buffer")

        except Exception as e:
            self._log(f"Error handling reset: {e}", "error")


    def _handle_stop(self, event: Any = None) -> bool:
        self._log("stop signal was received")
        return True


    def _process_input_event(self, event: Dict) -> bool:
        dora_id = event["id"]

        try:
            # Check if it is observation data
            if dora_id in self.buffer_features.keys():
                if not self.episode_start:
                    # continue
                    return False
                value = event["value"].to_numpy()
                self._handle_observation(dora_id, value)
                return False

            # Check if it is a known handler
            if dora_id in self.input_handlers:
                handler = self.input_handlers[dora_id]

                # Special handling for stop event return value
                if dora_id == "stop":
                    return handler(event)
                else:
                    handler(event)
                    return False
            else:
                self._log(f"Unknown input ID: {dora_id}", "warning")
                return False

        except Exception as e:
            self._log(f"Error processing {dora_id}: {e}", "error")
            return False


    def _validate_config(self) -> None:
        required_keys = ["features", "fps"]
        for key in required_keys:
            if key not in self.dataset_config:
                raise ValueError(f"Missing required config key: {key}")

        if not self.buffer_features:
            raise ValueError("No valid buffer features found")


    def run(self) -> None:
        if self.node is None:
            raise RuntimeError("Node not initialized. Call setup() first.")

        try:
            self._validate_config()

            for event in self.node:
                if event["type"] == "INPUT":
                    should_exit = self._process_input_event(event)
                    if should_exit:
                        break

        except KeyboardInterrupt:
            self._log("Received keyboard interrupt")
        except Exception as e:
            self._log(f"Unexpected error in main loop: {e}", "error")
        finally:
            self._log("node was stopped")




def main():
    obs_node = AstrabotObsNode()
    obs_node.setup()
    obs_node.run()


if __name__ == "__main__":
    main()

