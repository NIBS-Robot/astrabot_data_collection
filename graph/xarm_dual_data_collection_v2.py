#!/usr/bin/env python3

from robot_common.dora_nodes.groups import XArmDualGroup
from robot_common.dora_nodes.keyboard.keyboard_node import KeyboardNode
from robot_runtime.dora_nodes.livekit_bridge import LivekitBridge
from robot_data_collection.node.teleop.teleop_livekit_node import (
    TeleopLivekitNodeConfig,
)
from robot_runtime.dora import DoraGraph, NodeInput, TimerOutput, NodeOutput


def main():
    robot = XArmDualGroup()
    keyboard = KeyboardNode(id="keyboard")
    teleop = TeleopLivekitNodeConfig(id="teleop")
    bridge = LivekitBridge(
        id="robot_livekit",
        inputs=[
            NodeInput(name="tick", data_type="timer").with_source(
                TimerOutput(interval="millis/33")
            ),
            NodeInput(name="stop"),
        ],
        outputs=[],
        envs={
            "RUST_LOG": "info",
            "FPS": 30,
            "TOKIO_WORKER_THREADS": 5,
            "LIVEKIT_SERVER_IP": "192.168.10.18",
            "LIVEKIT_SERVER_PORT": 7880,
            "LIVEKIT_TOKEN_PORT": 5000,
            "LIVEKIT_ROOM_NAME": "dual-room",
            "LIVEKIT_IDENTITY": "TABLE_XARM",
        },
    )

    # stop
    keyboard.outputs["esc"].with_sinks(
        [
            robot.inputs["stop"],
            bridge.inputs["stop"],
            teleop.inputs["stop"],
        ]
    )


if __name__ == "__main__":
    main()
