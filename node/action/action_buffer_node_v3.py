'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-06 12:17:34
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-06 21:30:26
FilePath: /rndcode/projects/robot_policy_deploy/node/action/action_buffer_node_v3.py
Description: action buffer node v3:
- Initialize the action buffer based on the registered setup name.
- Dynamically initialize the number of action buffers based on the action meta.
- This deprecates the so-called `dual_action_buffer_node.py` hardcoded for dual arm.
- The action interpolation is now handled inside of the policy.
'''

import os
import dora
import pyarrow as pa
from robot_common.robot_setups import RobotConfig
from robot_policy_deploy.common.action.action_buffers_v3 import MultiActionBuffer


def main():
    # ENV variables
    sample_fps = float(os.getenv("SAMPLE_FPS", 15.0))
    control_fps = float(os.getenv("CONTROL_FPS", 200.0))
    interpolate_redundancy = int(os.getenv("INTERPOLATE_REDUNDANCY", 0))
    robot_type = os.getenv("ROBOT_TYPE")
    replan_timeout = float(os.getenv("REPLAN_TIMEOUT", 5.0))

    assert robot_type is not None, "ROBOT_TYPE is not set."

    # Get action meta from the registered robot config.
    robot_config = RobotConfig.get_config_from_name(robot_type)
    action_buffer = MultiActionBuffer(
        action_meta=robot_config.actions,
        sample_fps=sample_fps,
        control_fps=control_fps,
        interpolate_redundancy=interpolate_redundancy,
    )

    # Rollout status control.
    rollout_status = False
    is_replan_trigger_sent = False  # Avoid sending replanning trigger multiple times.
    # If new action prediction is not arrived within timeout seconds, send replanning trigger.
    replan_trigger_timeout_steps = int(sample_fps * replan_timeout)
    replan_accumulated_steps = 0

    # Main loop.
    node = dora.Node()
    for event in node:
        if event["type"] != "INPUT":
            continue
        match event["id"]:
            case "rollout_toggle":
                # Controls rollout.
                rollout_status = not rollout_status
                print("[ActionBufferNode] Rollout toggle: ", rollout_status)

            case "action_popping_tick":
                # Pop action from the action buffer.
                if not rollout_status:
                    continue
                action = action_buffer.pop()
                if action is None:
                    continue
                # Check if replanning is needed.
                if action_buffer.replanning_needed:
                    if not is_replan_trigger_sent or replan_accumulated_steps > replan_trigger_timeout_steps:
                        # Send replanning trigger and reset the accumulated steps.
                        node.send_output("replan_trigger", pa.array([True]))
                        is_replan_trigger_sent = True
                        replan_accumulated_steps = 0
                    else:
                        # Replan trigger already sent, accumulate the steps.
                        replan_accumulated_steps += 1

                for action_name, action_value in action.items():
                    node.send_output(
                        f"{action_name}_exec",
                        pa.array(action_value),
                        metadata={"is_valid": True},
                    )
            case "action_pred":
                # Update action buffer with the new action prediction.
                # Recover the shape of the action.
                action_step = event["metadata"]["action_step"]
                action_pred = event["value"].to_numpy().reshape(action_step, -1)
                action_buffer.update_action(action_pred)
                assert not action_buffer.replanning_needed, \
                    "Replanning is not properly implemented."
                is_replan_trigger_sent = False
                replan_accumulated_steps = 0
            case "reset":
                # Reset everything.
                rollout_status = False
                is_replan_trigger_sent = False
                replan_accumulated_steps = 0
                action_buffer.reset()
            case "stop":
                # Stop the node.
                rollout_status = False
                is_replan_trigger_sent = False
                replan_accumulated_steps = 0
                action_buffer.reset()
                break
    print("[ActionBufferNode] Node stopped.")
    return


if __name__ == "__main__":
    main()
