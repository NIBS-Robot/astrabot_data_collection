import time
from robot_common.robot_setups.xarm.control.xarm_gripper_robot_control import (
    XarmGripperRobotControl,
)
from retriever.integrations.dora_astra import Flow, Field, create_field, trigger, Rate
from dataclasses import dataclass
import numpy as np


@dataclass
class XArmDualControlInput:
    action: Field = create_field(
        type_=np.ndarray, description="Desired Action", required=True
    )
    reset: Field = create_field(type_=bool, description="Reset signal", required=False)
    stop: Field = create_field(type_=bool, description="Stop signal", required=False)


# TODO: description
@dataclass
class XArmDualControlOutput:
    joint_angle: Field = create_field(
        type_=np.ndarray, description="Joint angle", required=True
    )
    ee_pose: Field = create_field(
        type_=np.ndarray, description="End-effector pose", required=True
    )
    gripper_position: Field = create_field(
        type_=np.ndarray, description="Gripper position", required=True
    )
    action: Field = create_field(
        type_=np.ndarray, description="Desired Action", required=True
    )


@trigger(Rate(30))
class XArmDualControlFlow(Flow[XArmDualControlInput, XArmDualControlOutput]):
    def __init__(self, arm_ip: str, teleop_mode: bool, gripper_enabled: bool = True):
        super().__init__()
        self.arm_ip: str = arm_ip
        self.teleop_mode: bool = teleop_mode
        self.gripper_enabled: bool = gripper_enabled
        self.robot: XarmGripperRobotControl

    def _runtime_init(self):
        self.logger.info(f"Teleop mode: {self.teleop_mode}")
        self.logger.info(f"Xarm IP: {self.arm_ip}")
        self.logger.info(f"Gripper enabled: {self.gripper_enabled}")
        self.robot = XarmGripperRobotControl(
            xarm_ip=self.arm_ip,
            is_radian=True,
            is_gripper_enabled=self.gripper_enabled,
        )
        self.robot.activation()
        # robot.reset()
        time.sleep(1.0)
        self.robot.reset()
        time.sleep(2.0)
        self.logger.info("Spinning...")

    async def __call__(self, triggered_by: Field | None = None):
        if triggered_by is None:
            self._handle_tick()
            return

        match triggered_by:
            case self.inputs.action:
                self._handle_action()
            case self.inputs.reset:
                pass
                # TODO: implement this
                # self.robot.reset()

    def _handle_tick(self):
        """Handle tick event to update the state of the robot."""

        # Enabling updating state at a lower rate like 50Hz, even though xarm can update state at 2000hz.
        # TODO(siyuan): Maybe use a new thread for this? We shuold avoid blocking the main thread.
        # start_ts = time.time()
        # states = self.robot.get_state()
        # for key in ("joint_angle", "ee_pose", "gripper_position"):
        #     self.set_output(getattr(self.outputs, key), pa.array(states[key]))
        # end_ts = time.time()
        # print("[xarm_wsg_control] State update time: ", end_ts - start_ts)

    def _handle_action(self):
        # End effector pose control.
        action = self.get_input(self.inputs.action)
        if action is None or len(action) == 1:
            if self.teleop_mode:
                self.robot.set_new_origin()

            return

        if self.teleop_mode:
            action = self.robot.teleop_convert(action)
            # self.set_output(self.outputs.action, action)
        # print(f"!!Action: {action}")
        self.robot.step(action)
