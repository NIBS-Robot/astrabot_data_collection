"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-04-03 18:17:03
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-05-08 19:28:57
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/policy/pi0_jax_node.py
Description:
"""

import logging
import os
from typing import Dict, Any, Optional
import numpy as np

# Import policy-related modules
# You may need to adjust these imports based on your actual module structure
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config
import dora
import pyarrow as pa
from robot_common.utils.transform_util import Transform

logger = logging.getLogger(__name__)


def initialize_policy(ckpt_path, config_name, default_prompt):
    """Initialize the policy with the given config and checkpoint."""

    logger.info(f"Initializing policy with config {config_name} from {ckpt_path}")

    # # Initialize JAX
    # jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")

    # Initialize policy
    config = _config.get_config(config_name)
    policy = _policy_config.create_trained_policy(
        config,
        ckpt_path,
        # default_prompt="Pour the breans from the cup to the target, and place the cup on the holder"
        default_prompt=default_prompt,
    )

    logger.info(f"Initialized policy: {policy.metadata}")

    return policy


def process_observation(
    policy, obs_dict: Dict[str, Any], prompt: Optional[str]
) -> Optional[np.ndarray]:
    """
    Process the observation through the policy.

    Args:
        obs_dict: The observation data dictionary

    Returns:
        The predicted action or None if processing failed
    """
    if not obs_dict or not policy:
        return None

    try:
        # # Format observation to match policy expectations
        # observation = {
        #     "observation_images_head": np.array(obs_dict["observation_images_head"]).reshape(480, 640, 3),
        #     "observation_images_left_wrist": np.array(obs_dict["observation_images_left_wrist"]).reshape(480, 640, 3),
        #     "observation_images_right_wrist": np.array(obs_dict["observation_images_right_wrist"]).reshape(480, 640, 3),
        #     "observation_states_ee_pose_left": np.array(obs_dict["observation_states_ee_pose_left"]),
        #     "observation_states_joint_angle_left": np.array(obs_dict["observation_states_joint_angle_left"]),
        #     "observation_states_gripper_position_left": np.array(obs_dict["observation_states_gripper_position_left"]),
        #     "observation_states_ee_pose_right": np.array(obs_dict["observation_states_ee_pose_right"]),
        #     "observation_states_joint_angle_right": np.array(obs_dict["observation_states_joint_angle_right"]),
        #     "observation_states_gripper_position_right": np.array(obs_dict["observation_states_gripper_position_right"]),
        #     # Add prompt if using language instructions
        #     # "prompt": "your instruction here"  # optional
        # }
        # Format observation to match policy expectations
        observation = {
            "observation_images_right_eye": np.array(
                obs_dict["observation_images_right_eye"]
            ).reshape(480, 640, 3),
            "observation_images_chest": np.array(
                obs_dict["observation_images_chest"]
            ).reshape(480, 640, 3),
            "observation_images_left_wrist": np.array(
                obs_dict["observation_images_left_wrist"]
            ).reshape(480, 640, 3),
            "observation_images_right_wrist": np.array(
                obs_dict["observation_images_right_wrist"]
            ).reshape(480, 640, 3),
            "observation_states_ee_pose_left": np.array(
                obs_dict["observation_states_ee_pose_left"]
            ),
            "observation_states_joint_angle_left": np.array(
                obs_dict["observation_states_joint_angle_left"]
            ),
            "observation_states_gripper_position_left": np.array(
                obs_dict["observation_states_gripper_position_left"]
            ),
            "observation_states_ee_pose_right": np.array(
                obs_dict["observation_states_ee_pose_right"]
            ),
            "observation_states_joint_angle_right": np.array(
                obs_dict["observation_states_joint_angle_right"]
            ),
            "observation_states_gripper_position_right": np.array(
                obs_dict["observation_states_gripper_position_right"]
            ),
        }
        if prompt:
            observation["prompt"] = prompt

        # # Print shapes of all keys
        # print("\n[Policy Node] Observation shapes:")
        # for key, value in observation.items():
        #     print(f"{key}: {value.shape}")

        # Run policy inference
        result = policy.infer(observation)
        action_pred = result["actions"]

        logger.info(f"Action predicted shape: {action_pred.shape}")
        logger.debug(f"Action predicted: {action_pred}")

        return action_pred

    except Exception as e:
        logger.error(f"Error processing observation: {e}")
        import traceback

        logger.error(traceback.format_exc())
        return None


def main():
    """Main entry point of the script."""
    ckpt_path = str(os.getenv("CKPT_PATH"))
    config_name = str(os.getenv("CONFIG_NAME"))
    default_prompt = str(os.getenv("DEFAULT_PROMPT"))
    policy = initialize_policy(ckpt_path, config_name, default_prompt)

    # ================Initialize dora.===============
    node = dora.Node()
    prompt = None
    # print("[Policy Node] Spinning.")
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            match dora_id:
                case "obs_dict":
                    obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                    action_pred = process_observation(policy, obs_dict, prompt)

                    # Transform gripper values to be (1 - current_value) using vectorized operations
                    # Assuming action_pred has shape (50, 16) and gripper values are at indices 7 and 15
                    # action_pred[:, 7] = abs(0.9 - action_pred[:, 7])   # Left gripper
                    # action_pred[:, 15] = abs(0.9 - action_pred[:, 15])  # Right gripper
                    # print(f"action_pred gripper: {action_pred[0, 7]} {action_pred[0, 15]}")
                    # event["metadata"]["action_step"] = 25
                    # action_pred = action_pred[:25, ...]
                    # node.send_output(
                    #     "action_pred",
                    #     pa.array(action_pred.ravel()),
                    #     metadata=event["metadata"],
                    # )

                    # print(f"action_pred: {action_pred[0] * 180 / np.pi}")

                    # print(f"action_pred shape: {action_pred.shape}")
                    # TODO: transfrom rotation6d to euler
                    event["metadata"]["action_step"] = 25
                    action_pred = action_pred[:25, ...]
                    # print(f"action_pred shape: {action_pred.shape}")
                    action_pred_left = action_pred[..., :10]
                    action_pred_right = action_pred[..., 10:]
                    pose_tf_left = Transform.from_rep(
                        action_pred_left[..., :9],
                        from_rep="rotation_6d",
                    )
                    target_pose_left = pose_tf_left.to_rep(
                        "euler", seq="ZYX", degrees=False, euler_in_rpy=True
                    )
                    pose_tf_right = Transform.from_rep(
                        action_pred_right[..., :9],
                        from_rep="rotation_6d",
                    )
                    target_pose_right = pose_tf_right.to_rep(
                        "euler", seq="ZYX", degrees=False, euler_in_rpy=True
                    )
                    action_pred_euler = np.hstack(
                        [
                            target_pose_left,
                            action_pred_left[..., -1:],
                            target_pose_right,
                            action_pred_right[..., -1:],
                        ]
                    )
                    print(f"action_pred_euler: {action_pred_euler[0]}")
                    # print(f"[Policy Node] Action predicted: {action_pred}")
                    node.send_output(
                        "action_pred",
                        pa.array(action_pred_euler.ravel()),
                        metadata=event["metadata"],
                    )
                # =================Buffer Observation===============
                case "stop":
                    break
                case "language_input":
                    prompt = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"[Policy Node] Updating prompt to: {prompt}")
                case "voice_input":
                    prompt = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"[Policy Node] Updating prompt to: {prompt}")

    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()
