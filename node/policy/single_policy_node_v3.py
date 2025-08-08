'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 12:08:54
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-07 20:01:23
FilePath: /rndcode/projects/robot_policy_deploy/node/policy/single_policy_node_v3.py
Description: Dora-based xarm-wsg action buffered control.
'''

import os
import dora
import json
import pyarrow as pa
from robot_policy_deploy.deploy_configs_v3 import SinglePolicyDeployConfig
from robot_policy_deploy.common.policy.deploy_policy_wrapper_v3 import SinglePolicyDeployWrapper


def main():
    # Prepare the deployment config.
    pretrained_policy_path = str(os.getenv("CKPT_PATH"))
    control_fps = float(os.getenv("CONTROL_FPS"))
    device = str(os.getenv("DEVICE", "cuda"))
    n_action_steps = os.getenv("N_ACTION_STEPS", None)
    if n_action_steps is not None:
        n_action_steps = int(n_action_steps)
    interpolation_redundancy = int(os.getenv("INTERPOLATION_REDUNDANCY", 0))
    use_rtc = bool(int(os.getenv("USE_RTC", 0)))
    prompt = os.getenv("DEFAULT_PROMPT", "Perform the default action.")
    norm_images = bool(int(os.getenv("NORM_IMAGES", 1)))
    torch_compile = bool(int(os.getenv("TORCH_COMPILE", 1)))
    action_relative_to_pose = os.getenv("ACTION_RELATIVE_TO_POSE", None)
    if action_relative_to_pose is not None:
        action_relative_to_pose = json.loads(action_relative_to_pose)
        print(f"[Policy Node] Action relativity override: {action_relative_to_pose}")


    cfg = SinglePolicyDeployConfig(
        pretrained_policy_path=pretrained_policy_path,
        control_fps=control_fps,
        device=device,
        n_action_steps=n_action_steps,
        interpolation_redundancy=interpolation_redundancy,
        use_rtc=use_rtc,
        prompt=prompt,
        norm_images=norm_images,
        torch_compile=torch_compile,
        action_relative_to_pose=action_relative_to_pose,
    )

    deploy_policy = SinglePolicyDeployWrapper(cfg)

    # Main loop.
    node = dora.Node()
    for event in node:
        if event["type"] != "INPUT":
            continue
        # event: Getting event from teleop node.
        dora_id = event["id"]
        match dora_id:
            case "obs_dict":
                # This is the way of getting the dictionary from pa,
                # but cannot take advantage of zero copy.
                obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                print(f"[Policy Node] Triggered by obs_dict.")
                action_pred = deploy_policy.predict_action(obs_dict)
                print("--------------------------------")
                for key in action_pred.keys():
                    print(f"[Policy Node] {key} action pred with shape {action_pred[key].shape}.")
                print("--------------------------------")
                # {"action_left": [1, T, D], "action_right": [1, T, D], ...}
                node.send_output(
                    "action_pred",
                    pa.array([action_pred]),
                    metadata=event["metadata"],
                )
            case "deploy_stats":
                print(f"[Policy Node] Deploy stats received.")
                deploy_stats = event["value"].to_numpy(zero_copy_only=False)[0]
                print(f"[Policy Node] Deploy stats {deploy_stats}, {type(deploy_stats)}")
                deploy_policy.update_deployment_latency_stats(deploy_stats)
            case "update_prompt":
                prompt = event["value"].to_numpy(zero_copy_only=False)[0]
                print(f"[Policy Node] Updating prompt to: {prompt}")
                deploy_policy.update_prompt(prompt)
            # =================Buffer Observation===============
            case "stop":
                break
    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()
