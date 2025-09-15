#!/usr/bin/env python3

import time
from robot_common.dora_nodes.groups import XArmDualGroup
from robot_common.dora_nodes.keyboard.keyboard_node import KeyboardNode
from robot_runtime.dora_nodes.robot_daemon import (
    RobotDaemon,
    TokenServerAuthConfig,
    AuthConfig,
)
from robot_runtime.dora import (
    DoraGraph,
    NodeInput,
    TimerOutput,
    NodeOutput,
    PythonSource,
    DoraNode,
    DataType,
)
from robot_planning.nodes.simple_planning_node import SimplePlanningNodeConfig


def main():
    """
    XArm Dual Data Collection Graph that demonstrates:
    1. Robot sensors (cameras, joint angles, poses) exposing data to robot daemon
    2. Robot daemon exposing data to LiveKit
    3. Robot daemon subscribing to LiveKit teleop data and forwarding to robot control
    4. Data collection and planning nodes
    """
    start_time = time.time()

    # ========================================
    # ROBOT HARDWARE NODES
    # ========================================
    robot = XArmDualGroup()
    keyboard = KeyboardNode(id="keyboard")

    # ========================================
    # TELEOP NODE OUTPUTS (VR Controller Data)
    # ========================================

    # Actions: pose + quat + gripper = 3 + 4 + 1
    action_r_output = NodeOutput(name="Action_R")
    action_l_output = NodeOutput(name="Action_L")
    action_head_output = NodeOutput(name="Action_Head")

    # Buttons: Boolean
    button_a_output = NodeOutput(name="Button_A")
    button_b_output = NodeOutput(name="Button_B")
    button_x_output = NodeOutput(name="Button_X")
    button_y_output = NodeOutput(name="Button_Y")

    # For mode two signals
    fun_button_a_output = NodeOutput(name="Fun_Button_A")
    fun_button_b_output = NodeOutput(name="Fun_Button_B")
    fun_button_x_output = NodeOutput(name="Fun_Button_X")
    fun_button_y_output = NodeOutput(name="Fun_Button_Y")

    # Function States
    func_calibrate_output = NodeOutput(name="Function_Calibrate")
    func_current_mode_output = NodeOutput(name="Function_CurrentMode")
    fun_status_corrected_output = NodeOutput(name="Fun_status_corrected")
    fun_status_abort_output = NodeOutput(name="Fun_status_abort")
    fun_status_smooth_output = NodeOutput(name="Fun_status_smooth")
    fun_status_fail_output = NodeOutput(name="Fun_status_fail")
    fun_exit_output = NodeOutput(name="Fun_exit")

    # ========================================
    # TELEOP NODE
    # ========================================

    teleop_raw_data_input = NodeInput(name="teleop_raw_data")
    teleop = DoraNode(
        id="teleop",
        source=PythonSource(
            module="robot_data_collection.node.teleop.teleop_livekit_node"
        ),
        inputs=[
            NodeInput(name="tick", data_type="timer"),
            NodeInput(name="stop"),
            teleop_raw_data_input,
        ],
        outputs=[
            action_r_output,
            action_l_output,
            action_head_output,
            button_a_output,
            button_b_output,
            button_x_output,
            button_y_output,
            fun_button_a_output,
            fun_button_b_output,
            fun_button_x_output,
            fun_button_y_output,
            func_calibrate_output,
            func_current_mode_output,
            fun_status_corrected_output,
            fun_status_abort_output,
            fun_status_smooth_output,
            fun_status_fail_output,
            fun_exit_output,
        ],
    )
    teleop.map_inputs(
        {"tick": TimerOutput(interval="millis/5"), "stop": keyboard.outputs["esc"]}
    )
    # ========================================
    # PLANNING NODE
    # ========================================

    planning = SimplePlanningNodeConfig(
        id="planning",
        envs={
            "SKILL_CONFIG": "../config/xarm_dual/xarm_dual_final_packing.yaml",
            "SKILL_LIBRARY_PATH": "../../robot_common/skills/skill_library/xarm_dual",
        },
    )

    # ========================================
    # DATA BUFFER & RECORDER OUTPUTS
    # ========================================

    # Data buffer outputs
    obs_dict_output = NodeOutput(name="obs_dict")
    obs_dict_remote_output = NodeOutput(name="obs_dict_remote")

    # Recorder outputs
    episode_status_output = NodeOutput(name="episode_status")
    data_collection_instruction_output = NodeOutput(name="data_collection_instruction")

    # ========================================
    # DATA BUFFER NODE
    # ========================================

    data_buffer = DoraNode(
        id="data_buffer",
        source=PythonSource(
            module="robot_common.dora_nodes.data_buffer.data_buffer_node"
        ),
        inputs=[
            NodeInput(name="tick", data_type="timer"),
            NodeInput(name="observation_images_right_eye", data_type=DataType.IMAGE),
            NodeInput(name="observation_images_left_wrist", data_type=DataType.IMAGE),
            NodeInput(name="observation_images_right_wrist", data_type=DataType.IMAGE),
            NodeInput(name="observation_images_left_eye", data_type=DataType.IMAGE),
            NodeInput(name="observation_images_chest", data_type=DataType.IMAGE),
            # Robot state inputs
            NodeInput(name="observation_states_joint_angle_left"),
            NodeInput(name="observation_states_joint_angle_right"),
            NodeInput(name="observation_states_ee_pose_left"),
            NodeInput(name="observation_states_ee_pose_right"),
            NodeInput(name="observation_states_gripper_position_left"),
            NodeInput(name="observation_states_gripper_position_right"),
            # Action inputs
            NodeInput(name="action_left"),
            NodeInput(name="action_right"),
            # Control inputs
            NodeInput(name="episode_status"),
            NodeInput(name="reset"),
            NodeInput(name="stop"),
        ],
        outputs=[obs_dict_output, obs_dict_remote_output],
        envs={
            "MODE": "data_collection",
            "ROBOT_TYPE": "xarm_dual",
            "DATA_RETRIVAL_LATENCY": "0.001",
        },
    )
    data_buffer.map_inputs(
        {
            "tick": TimerOutput(interval="millis/33"),
            "observation_images_right_eye": robot.head_cam.left_eye,
            "observation_images_left_wrist": robot.head_cam.right_eye,
            "observation_images_right_wrist": robot.right_wrist_camera.output,
            "observation_images_left_eye": robot.left_wrist_camera.output,
            "observation_images_chest": robot.chest_cam.output,
            "observation_states_joint_angle_left": robot.control_left.joint_angle,
            "observation_states_joint_angle_right": robot.control_right.joint_angle,
            "observation_states_ee_pose_left": robot.control_left.ee_pose,
            "observation_states_ee_pose_right": robot.control_right.ee_pose,
            "observation_states_gripper_position_left": robot.control_left.gripper_position,
            "observation_states_gripper_position_right": robot.control_right.gripper_position,
            "action_left": robot.control_left.action,
            "action_right": robot.control_right.action,
            "episode_status": episode_status_output,
            "reset": button_b_output,
            "stop": keyboard.outputs["esc"],
        }
    )

    # ========================================
    # RECORDER NODE
    # ========================================

    recorder = DoraNode(
        id="recorder",
        source=PythonSource(
            module="robot_data_collection.node.recorders.dataset_recorder_node"
        ),
        inputs=[
            NodeInput(name="obs_dict"),
            NodeInput(name="record_toggle"),
            NodeInput(name="status_abort"),
            NodeInput(name="status_smooth"),
            NodeInput(name="status_fail"),
            NodeInput(name="status_corrected"),
            NodeInput(name="terminate"),
            NodeInput(name="update_skill"),
        ],
        outputs=[episode_status_output, data_collection_instruction_output],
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
    recorder.map_inputs(
        {
            "obs_dict": obs_dict_output,
            "record_toggle": button_a_output,
            "status_abort": fun_status_abort_output,
            "status_smooth": fun_status_smooth_output,
            "status_fail": fun_status_fail_output,
            "status_corrected": fun_status_corrected_output,
            "terminate": keyboard.outputs["esc"],
            "update_skill": planning.skill_instruction,
        }
    )

    # ========================================
    # ROBOT DAEMON NODE
    # ========================================

    robot_name = "TABLE_XARM"
    robot_daemon = RobotDaemon(
        id="robot_daemon",
        livekit_url="ws://192.168.10.18:7880",
        auth_config=AuthConfig(
            provider=TokenServerAuthConfig(
                server_ip="192.168.10.18",
                token_port="5000",
                identity=robot_name,
                room_name="dual-room",
            )
        ),
    )

    # Configure robot daemon to expose data to LiveKit
    robot_daemon.expose(
        [
            robot.head_cam.left_eye,  # Camera outputs
            robot.head_cam.right_eye,
            robot.chest_cam.output,
            robot.left_wrist_camera.output,
            robot.right_wrist_camera.output,
            robot.control_left.joint_angle,  # Sensor data
            robot.control_right.joint_angle,
            robot.control_left.ee_pose,
            robot.control_right.ee_pose,
            robot.control_left.gripper_position,
            robot.control_right.gripper_position,
            obs_dict_remote_output,  # Data buffer output
            data_collection_instruction_output,  # Recorder output
        ]
    )

    # Configure robot daemon to subscribe to LiveKit teleop commands
    robot_daemon.subscribe({f"teleop_{robot_name}": teleop_raw_data_input})

    # Set environment variables for robot daemon
    robot_daemon.envs.update(
        {
            "RUST_LOG": "info",
            "TOKIO_WORKER_THREADS": "5",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://192.168.10.13:4317",
        }
    )

    # ========================================
    # NODE CONNECTIONS
    # ========================================

    # Robot group connections
    robot.input_ports.stop.with_source(keyboard.outputs["esc"])
    robot.input_ports.reset.with_source(button_b_output)
    robot.input_ports.action_left.with_source(action_l_output)
    robot.input_ports.action_right.with_source(action_r_output)
    robot.input_ports.episode_status.with_source(episode_status_output)

    # # Planning node connections
    planning.inputs["next_skill"].with_source(button_x_output)
    planning.inputs["reset"].with_source(button_b_output)
    planning.inputs["terminate"].with_source(keyboard.outputs["esc"])
    planning.inputs["episode_status"].with_source(episode_status_output)
    planning.inputs["send_instruction"].with_source(fun_button_y_output)

    # ========================================
    # BUILD GRAPH
    # ========================================

    # Add nodes to graph
    nodes = [
        robot_daemon,
        robot,
        keyboard,
        teleop,
        planning,
        data_buffer,
        recorder,
    ]

    graph = DoraGraph(name="xarm_dual_data_collection_v2", nodes=nodes)

    # Build and run
    build_time = time.time()
    duration = build_time - start_time
    print(f"Time from start to graph.build(): {duration:.4f} seconds")
    graph.run()


if __name__ == "__main__":
    main()
