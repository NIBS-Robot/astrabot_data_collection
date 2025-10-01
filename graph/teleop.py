#!/usr/bin/env python3
"""
Teleop integration program that connects RobotDaemon to TeleopLivekitFlow.

This program establishes the connection between the robot daemon (robotd)
and the teleop livekit flow, enabling VR-based teleoperation with proper
data routing and action handling.
"""

import typer

from retriever.integrations.dora_astra.executor import ExecutionManager
from retriever.integrations.dora_astra.robot_daemon import (
    RobotDaemon,
    RobotDaemonConfig,
)

# Import the teleop livekit flow
from robot_data_collection.flow.teleop_livekit_flow import TeleopLivekitFlow
from robot_common.robot_setups.xarm.nodes.xarm_dual_control_flow import (
    XArmDualControlFlow,
)


app = typer.Typer(
    help="Teleop-RobotD Integration - Connect VR teleop to robot daemon",
    pretty_exceptions_enable=False,
)


@app.command()
def run(
    livekit_ip: str = typer.Option(
        "192.168.10.18",
        "--livekit-ip",
        "-i",
        help="LiveKit server IP address",
    ),
    xarm_ip: str = typer.Option(
        "192.168.10.239",
        "--xarm-ip",
        "-x",
        help="XArm IP address",
    ),
):
    """
    Run the teleop-robotd integration.

    Connect VR-based teleoperation to the robot daemon for real-time control.
    """
    teleop_flow = TeleopLivekitFlow()
    robotd_flow = RobotDaemon()
    robot_flow = XArmDualControlFlow(
        arm_ip=xarm_ip, teleop_mode=True, gripper_enabled=False
    )
    robot_daemon_config = RobotDaemonConfig(
        LIVEKIT_SERVER_IP=livekit_ip,
        LIVEKIT_ROOM_NAME="retriever-room",
        LIVEKIT_IDENTITY="test-robotd",
    )
    robotd_flow.get_flow().with_envs(robot_daemon_config.model_dump())

    robotd_flow.subscribe(teleop_flow, {"teleop_raw_data": "teleop_test-robotd"})

    teleop_flow.O.Action_R >> robot_flow.I.action
    teleop_flow.O.Button_B >> robot_flow.I.reset

    all_flows = [teleop_flow, robotd_flow.get_flow(), robot_flow]

    manager = ExecutionManager(all_flows, dataflow_name="teleop_robotd")
    manager.execute()


if __name__ == "__main__":
    app()
