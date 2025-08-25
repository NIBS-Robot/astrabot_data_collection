#!/usr/bin/env python3

import time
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
    start_time = time.time()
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
        source=PythonSource(
            module="robot_common.dora_nodes.data_buffer.data_buffer_node"
        ),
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
        outputs=[
            NodeOutput(name="obs_dict"),
            NodeOutput(name="obs_dict_remote"),
        ],
        envs={
            "MODE": "data_collection",
            "ROBOT_TYPE": "xarm_dual",
            "DATA_RETRIVAL_LATENCY": "0.001",
        },
    )

    recorder = DoraNode(
        id="recorder",
        source=PythonSource(
            module="robot_data_collection.node.recorders.dataset_recorder_node"
        ),
        inputs=[
            NodeInput(name="obs_dict").with_source(data_buffer.outputs["obs_dict"]),
            # Keyboard control
            NodeInput(name="record_toggle").with_source(teleop.outputs["Button_A"]),
            # Save status control.
            NodeInput(name="status_abort").with_source(
                teleop.outputs["Fun_status_abort"]
            ),
            NodeInput(name="status_smooth").with_source(
                teleop.outputs["Fun_status_smooth"]
            ),
            NodeInput(name="status_fail").with_source(
                teleop.outputs["Fun_status_fail"]
            ),
            NodeInput(name="status_corrected").with_source(
                teleop.outputs["Fun_status_corrected"]
            ),
            # Terminate the program.
            NodeInput(name="terminate").with_source(keyboard.outputs["esc"]),
            # Set current skill from planning node
            NodeInput(name="update_skill").with_source(planning.skill_instruction),
        ],
        outputs=[
            NodeOutput(name="episode_status"),
            NodeOutput(name="data_collection_instruction"),
        ],
        envs={
            "RESUME_PATH": "/home/zhexin/workspace/rndcode/projects/robot_data_collection/graph/data/packing_v2",
            "ROBOT_TYPE": "xarm_dual",
            "SKILL_CONFIG": "../config/xarm_dual/xarm_dual_final_packing.yaml",
            "SKILL_LIBRARY_PATH": "../../robot_common/skills/skill_library/xarm_dual",
            "COLLECTOR_NAME": "Yu-chin",
            "VIDEO_ENCODE_METHOD": "cv2",
            "IMAGE_WRITER_THREADS": 16,
            "SEND_INSTRUCTION": 1,
            "USE_DEPTH": 1,
            "TASK_ID": "xarm_dual:packing",
            "FPS": 30,
        },
    )

    robot_name = "TABLE_XARM"
    bridge = LivekitBridge(
        id="robot_livekit",
        inputs=[
            NodeInput(name="tick", data_type="timer").with_source(
                TimerOutput(interval="millis/33")
            ),
            NodeInput(name="stop"),
            NodeInput(name="video_images_left_eye").with_source(
                robot.head_cam.left_eye
            ),
            NodeInput(name="video_images_right_eye").with_source(
                robot.head_cam.right_eye
            ),
            NodeInput(name="video_images_chest").with_source(robot.chest_cam.output),
            NodeInput(name="video_images_left_wrist").with_source(
                robot.left_wrist_camera.output
            ),
            NodeInput(name="video_images_right_wrist").with_source(
                robot.right_wrist_camera.output
            ),
            NodeInput(name="data_states_joint_angle_left").with_source(
                robot.control_left.joint_angle
            ),
            NodeInput(name="data_states_joint_angle_right").with_source(
                robot.control_right.joint_angle
            ),
            NodeInput(name="data_states_ee_pose_left").with_source(
                robot.control_left.ee_pose
            ),
            NodeInput(name="data_states_ee_pose_right").with_source(
                robot.control_right.ee_pose
            ),
            NodeInput(name="data_states_gripper_position_left").with_source(
                robot.control_left.gripper_position
            ),
            NodeInput(name="data_states_gripper_position_right").with_source(
                robot.control_right.gripper_position
            ),
            NodeInput(name="data_obs_buffer").with_source(
                data_buffer.outputs["obs_dict_remote"]
            ),
            NodeInput(name="data_boardcast").with_source(
                recorder.outputs["data_collection_instruction"]
            ),
        ],
        outputs=[NodeOutput(name=f"teleop_{robot_name}")],
        envs={
            "RUST_LOG": "info",
            "FPS": 30,
            "TOKIO_WORKER_THREADS": 5,
            "LIVEKIT_SERVER_IP": "192.168.10.18",
            "LIVEKIT_SERVER_PORT": 7880,
            "LIVEKIT_TOKEN_PORT": 5000,
            "LIVEKIT_ROOM_NAME": "dual-room",
            "LIVEKIT_IDENTITY": robot_name,
        },
    )

    # robot
    robot.input_ports.action_left.with_source(teleop.outputs["Action_L"])
    robot.input_ports.action_right.with_source(teleop.outputs["Action_R"])

    # teleop
    teleop.inputs["teleop_raw_data"].with_source(bridge.outputs[f"teleop_{robot_name}"])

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
    keyboard.outputs["esc"].with_sinks(
        sinks=[planning.inputs["terminate"]],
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

    # episode status
    recorder.outputs["episode_status"].with_sinks(
        nodes=[data_buffer, robot, planning], key="episode_status"
    )

    # planning
    planning.inputs["next_skill"].with_source(teleop.outputs["Button_X"])

    graph = DoraGraph(
        name="xarm_dual_data_collection_v2",
        nodes=[
            robot,
            keyboard,
            teleop,
            planning,
            data_buffer,
            recorder,
            bridge,
        ],
    )
    graph.build()
    build_time = time.time()
    duration = build_time - start_time
    print(f"Time from start to graph.build(): {duration:.4f} seconds")
    graph.run()


if __name__ == "__main__":
    main()
