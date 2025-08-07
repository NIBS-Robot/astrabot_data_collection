'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-06 12:17:34
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-06 14:15:10
FilePath: /rndcode/projects/robot_policy_deploy/node/action/action_buffer_node_async_v3 copy.py
Description: action buffer node v3:
- Initialize the action buffer based on the registered setup name.
- Dynamically initialize the number of action buffers based on the action meta.
- This deprecates the so-called `dual_action_buffer_node.py` hardcoded for dual arm.

'''
import os
import dora
import numpy as np
import pyarrow as pa
from robot_common.robot_setups import RobotConfig
from robot_policy_deploy.common.action.action_buffers_v3 import MultiActionBuffer

# from robot_learning.common.transform import Transform


def main():
    # ENV variables
    sample_fps = float(os.getenv("SAMPLE_FPS"))
    control_fps = float(os.getenv("CONTROL_FPS"))
    interpolate_redundancy = int(os.getenv("INTERPOLATE_REDUNDANCY"))
    robot_type = os.getenv("ROBOT_TYPE")

    robot_config = RobotConfig.get_config_from_name(robot_type)
    action_buffer = MultiActionBuffer(
        action_meta=robot_config.actions,
        sample_fps=sample_fps,
        control_fps=control_fps,
        interpolate_redundancy=interpolate_redundancy,
    )


    last_action = np.zeros((14,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False
    for event in node:
        if event["type"] == "INPUT":
            match event["id"]:
                case "rollout_toggle":
                    rollout_toggle = not rollout_toggle
                    node.send_output("recording", pa.array([rollout_toggle]))
                    # print("Rolling out..." if rollout_toggle else "Stopped!")
                case "action_popping_tick":
                    if rollout_toggle:
                        action = action_buffer.pop()
                        if action is None:
                            # print("Action buffer is empty.")
                            action = last_action
                            is_valid = False
                        else:
                            is_valid = True
                            last_action = action
                        metadata = {"is_valid": is_valid}
                        if (
                            action_buffer.replanning_needed
                            and not is_replan_trigger_sent
                        ):
                            node.send_output("replan_trigger", pa.array([True]))
                            is_replan_trigger_sent = True
                        # print(f"!!Action shape from buffer: {action.shape}")
                        node.send_output(
                            "action_left_exec",
                            pa.array(action[..., :7]),
                            metadata=metadata,
                        )
                        node.send_output(
                            "action_right_exec",
                            pa.array(action[..., 7:]),
                            metadata=metadata,
                        )
                        # print("!!Action left exec: ", action[..., :7])
                        # print("!!Action right exec: ", action[..., 7:])
                case "action_pred":
                    # print("!!Updating action buffer...")
                    action_step = event["metadata"]["action_step"]
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)
                    action_buffer.update_action(action_pred)
                    assert not action_buffer.replanning_needed
                    # print("!!Action buffer updated: ", len(action_buffer.action_buffer))
                    is_replan_trigger_sent = False
                case "stop_rollout":
                    rollout_toggle = False
                case "start_rollout":
                    rollout_toggle = True
                case "reset":
                    rollout_toggle = False
                    action_buffer.reset()
                    # print("!!Reset action buffer.")
                case "replan_policy_trigger_left":
                    if event["value"][0].as_py():
                        print("!!Replanning left arm.")
                        rollout_toggle = False
                        action_buffer.reset()
                case "replan_policy_trigger_right":
                    if event["value"][0].as_py():
                        print("!!Replanning right arm.")
                        rollout_toggle = False
                        action_buffer.reset()
                case "stop":
                    break
    return


if __name__ == "__main__":
    main()
