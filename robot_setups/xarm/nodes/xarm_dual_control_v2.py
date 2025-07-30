'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-02-20 12:08:54
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-24 11:50:52
FilePath: /rndcode/projects/common/robot_setups/xarm/nodes/xarm_dual_control_v2.py
Description: TODO: Unused.
1. Updated version of xarm_dual_control_node.py.

Inputs:
- action_policy: policy control action.
- action_teleop: teleop control action.
- reset: reset button.
- stop: stop button.

Outputs:
- action_exec: action actually executed.
'''
import os
import time
import dora
import pyarrow as pa
from robot_common.robot_setups.xarm.control.xarm_gripper_robot_control import XarmGripperRobotControl


def main():
    # ================Initialize robot.==============
    xarm_ip = str(os.getenv("XARM_IP"))
    # TODO: We may still need this to ensure safety.
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    # print("[xarm_wsg_control] Teleop mode: ", teleop_mode)
    print("[xarm_wsg_control] Xarm IP: ", xarm_ip)

    robot = XarmGripperRobotControl(
        xarm_ip=xarm_ip,
        is_radian=True  # Everything is in radian.
    )

    robot.activation()
    # robot.reset()
    time.sleep(1.0)
    robot.reset()
    time.sleep(2.0)
    print("[xarm_wsg_control] Spinning...")
    # ================Initialize dora.===============
    node = dora.Node()
    for event in node:
        # event: Getting event from teleop node.
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            if dora_id == "set_teleop_mode":
                teleop_mode = dora_data[0].as_py()  # True or False
                print("[xarm_wsg_control] Teleop mode set to: ", teleop_mode)
            elif dora_id == "action_teleop":
                if not teleop_mode:
                    # TODO: debug this.
                    print("Received teleop action but teleop mode is disabled.")
                    continue
                # End effector position control.
                # if not teleop_mode:
                # TODO(jinhong): Add a flag to indicate if the joystick grip is released.
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                if is_action_valid:
                    # In deployment this means this is the action to be executed;
                    # In teleop mode this means the trigger is pressed and action is sent.
                    # to_numpy() uses zero-copy, so avoid modifying orginal data in-place.
                    action = dora_data.to_numpy()  # In case of modifying original data.
                    action = robot.teleop_convert(action)
                    node.send_output("action_exec", pa.array(action))
                    # print("!!Action: ", action)
                    robot.step(action)
                else:
                    if teleop_mode:
                        robot.set_new_origin()
            elif dora_id == "action_policy":
                if teleop_mode:
                    # TODO: debug this.
                    print("Received policy action but teleop mode is enabled.")
                    continue
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                if is_action_valid:
                    # In deployment this means this is the action to be executed;
                    # In teleop mode this means the trigger is pressed and action is sent.
                    # to_numpy() uses zero-copy, so avoid modifying orginal data in-place.
                    action = dora_data.to_numpy()  # In case of modifying original data.
                    # action = robot.teleop_convert(action)
                    # node.send_output("action", pa.array(action))
                    # # print("!!Action: ", action)
                    robot.step(action)
            elif dora_id == "state_tick":
                # This is an optional way to update the state at a fixed frequency.
                # Enabling updating state at a lower rate like 50Hz, even though xarm can update state at 2000hz.
                # TODO(siyuan): We need to think about if put it here or after action execution.
                # start_ts = time.time()
                states = robot.get_state()
                for key, value in states.items():
                    node.send_output(key, pa.array(value))
                # end_ts = time.time()
                # print("[xarm_wsg_control] State update time: ", end_ts - start_ts)
            elif dora_id == "reset":
                print("Resetting robot.")
                pressed = dora_data[0].as_py()  # If True: On pressed / False: On released.
                if pressed:
                    robot.reset()
            elif dora_id == "stop":
                break
    robot.reset()
    time.sleep(3.0)
    robot.close()


if __name__ == "__main__":
    main()