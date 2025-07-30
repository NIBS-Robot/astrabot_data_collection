'''
Author: Si-Yuan Huang
Date: 2025-04-25 23:37:16
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-26 05:56:53
FilePath: /robot_learning/robot_learning/dora_node/node_struct/dora_node_structs.py
Description: dataclass to construct a dora graph.

'''
# from dataclasses import dataclass
from typing import Dict, List, Any


class DoraSingleMsg:
    node_id: str
    output_name: str

    def to_receicer_config(self):
        return f"{self.node_id}/{self.output_name}"

    def to_sender_config(self):
        return self.output_name


class DoraNodeInputs:
    def __init__(self, inputs: Dict[str, DoraSingleMsg]):
        for input_name, input_msg in inputs.items():
            setattr(self, input_name, input_msg)


class DoraNodeOutputs:
    def __init__(self, outputs: List[DoraSingleMsg]):
        self.outputs = outputs


class DoraSingleNodeConfig:
    dora_id: str
    required_inputs: List[str]
    required_outputs: List[str]
    optinal_envs: List[str]


class DoraSingleNode:
    node_id: str
    config: DoraSingleNodeConfig
    inputs: DoraNodeInputs
    outputs: DoraNodeOutputs
    envs_kwargs: Dict[str, Any]

    def validate_inputs(self):
        for input_name in self.config.required_inputs:
            if not hasattr(self.inputs, input_name):
                raise ValueError(f"Input {input_name} is required for node {self.node_id}")
        for env_name in self.envs_kwargs:
            assert env_name in self.config.optinal_envs, \
                f"Environment variable {env_name} is not required for node {self.node_id}"
        return

    def __init__(
        self,
        node_id: str,
        config: DoraSingleNodeConfig,
        inputs: DoraNodeInputs,
        outputs: DoraNodeOutputs,
        env_kwargs: Dict[str, str],
    ):
        self.node_id = node_id
        self.inputs = inputs
        self.outputs = outputs
        self.envs_kwargs = env_kwargs
        self.config = config
        self.validate_inputs()


class DoraGraph:
    def __init__(self, nodes: list[DoraSingleNode]):
        self.nodes = nodes

    def validate_graph(self):
        return


if __name__ == "__main__":
    camera_node_config = DoraSingleNodeConfig(
        node_id="camera_node",
        required_inputs=["tick"],
        required_outputs=["camera_output"],
        required_envs=["camera_id"],
        optinal_envs=["resolution"],
    )
