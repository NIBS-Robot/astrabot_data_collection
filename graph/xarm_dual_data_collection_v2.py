#!/usr/bin/env python3

from robot_common.dora_nodes.groups import XArmDualGroup
from robot_common.dora_nodes.keyboard.keyboard_node import KeyboardNode
from robot_runtime.dora_nodes.livekit_bridge import LivekitBridge
from robot_data_collection.node.teleop.teleop_livekit_node import (
    TeleopLivekitNodeConfig,
)
from robot_runtime.dora import (
    DoraGraph,
    NodeInput,
    TimerOutput,
    NodeOutput,
    PythonSource,
    DoraNode,
)
from robot_planning.nodes.simple_planning_node import SimplePlanningNodeConfig


def main():
    robot = XArmDualGroup()
    keyboard = KeyboardNode(id="keyboard")
    teleop = TeleopLivekitNodeConfig(id="teleop")
    # TODO: data collection group
    planning = SimplePlanningNodeConfig(
        id="planning",
        envs={
            "SKILL_CONFIG": "../config/xarm_dual/xarm_dual_final_packing.yaml",
            "SKILL_LIBRARY_PATH": "../../robot_common/skills/skill_library/xarm_dual",
        },
    )
    data_buffer = DoraNode(
        id="data_buffer",
        source="robot_common.dora_nodes.data_buffer.data_buffer_node",
        inputs=[
            NodeInput(name="tick", data_type="timer").with_source(
                TimerOutput(interval="millis/33")
            ),
            NodeInput(name="observation_images_right_eye").with_source(
                robot.head_cam.left_eye
            ),
            NodeInput(name="observation_images_left_wrist").with_source(
                robot.head_cam.right_eye
            ),
            NodeInput(name="observation_images_right_wrist").with_source(
                robot.right_wrist_camera.output
            ),
            NodeInput(name="observation_images_left_eye").with_source(
                robot.left_wrist_camera.output
            ),
            NodeInput(name="observation_images_chest").with_source(
                robot.chest_cam.output
            ),
            # # These states are got during action execution.
            NodeInput(name="observation_states_joint_angle_left").with_source(
                robot.control_left.joint_angle
            ),
            NodeInput(name="observation_states_joint_angle_right").with_source(
                robot.control_right.joint_angle
            ),
            NodeInput(name="observation_states_ee_pose_left").with_source(
                robot.control_left.ee_pose
            ),
            NodeInput(name="observation_states_ee_pose_right").with_source(
                robot.control_right.ee_pose
            ),
            NodeInput(name="observation_states_gripper_position_left").with_source(
                robot.control_left.gripper_position
            ),
            NodeInput(name="observation_states_gripper_position_right").with_source(
                robot.control_right.gripper_position
            ),
            # Action from teleop.
            NodeInput(name="action_left").with_source(robot.control_left.action),
            NodeInput(name="action_right").with_source(robot.control_right.action),
            # replan_trigger
            NodeInput(name="episode_status"),
            NodeInput(name="reset"),
            NodeInput(name="stop"),
        ],
    )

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
        nodes=[
            robot,
            bridge,
            teleop,
            data_buffer,
        ],
        key="stop",
    )

    # reset
    teleop.outputs["Button_B"].with_sinks(
        nodes=[
            robot,
            data_buffer,
            planning,
        ],
        key="reset",
    )


if __name__ == "__main__":
    main()
