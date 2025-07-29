'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-16 16:22:05
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-16 19:30:43
FilePath: /code/projects/robot_learning/robot_learning/policy/pi0_jax/scripts/test.py
Description: 
'''
import os

# Disable XLA autotuning that causes precision issues
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"

import jax.numpy as jnp
import numpy as np
import pathlib
from PIL import Image

from robot_learning.policy.pi0_jax.policies import xarm_dual_policy
import robot_learning.policy.pi0_jax.models.tokenizer as _tokenizer
import robot_learning.policy.pi0_jax.models.model as _model
import robot_learning.policy.pi0_jax.pi0_jax_config as _pi0_jax_config
from robot_learning.policy.pi0_jax.training import checkpoints as _checkpoints
from robot_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
from robot_learning.policy.pi0_jax import transforms
from robot_learning.policy.pi0_jax.models import tokenizer
from robot_learning.common.transform_util import Transform
from robot_learning.robot.xarm.xarm_task_configs import XarmMobileDualPI0JaxTaskConfig
from robot_learning.common.constants import PROMPT_PREFIX
import time


# Helper functions
def pad_to_dim(array, target_dim):
    current_dim = array.shape[-1]
    if current_dim >= target_dim:
        return array[..., :target_dim]
    padding = np.zeros(
        array.shape[:-1] + (target_dim - current_dim,), dtype=array.dtype
    )
    return np.concatenate([array, padding], axis=-1)


def make_xarm_example() -> dict:
    """Creates a random input example for the Xarm policy."""
    return {
        "observation_images_right_eye": np.random.randint(
            256, size=(3, 224, 224), dtype=np.uint8
        ),
        "observation_images_chest": np.random.randint(
            256, size=(3, 224, 224), dtype=np.uint8
        ),
        "observation_images_left_wrist": np.random.randint(
            256, size=(3, 224, 224), dtype=np.uint8
        ),
        "observation_images_right_wrist": np.random.randint(
            256, size=(3, 224, 224), dtype=np.uint8
        ),
        "observation_states_ee_pose_left": np.concatenate(
            [500 * np.random.rand(3), np.random.rand(6)]
        ),
        "observation_states_ee_pose_right": np.concatenate(
            [500 * np.random.rand(3), np.random.rand(6)]
        ),
        "observation_states_joint_angle_left": np.random.rand(7),  # joint angles
        "observation_states_joint_angle_right": np.random.rand(7),  # joint angles
        "observation_states_gripper_position_left": np.random.rand(
            1
        ),  # gripper position
        "observation_states_gripper_position_right": np.random.rand(
            1
        ),  # gripper position
    }


# Helper functions
def pad_to_dim(array, target_dim):
    current_dim = array.shape[-1]
    if current_dim >= target_dim:
        return array[..., :target_dim]
    padding = np.zeros(
        array.shape[:-1] + (target_dim - current_dim,), dtype=array.dtype
    )
    return np.concatenate([array, padding], axis=-1)


def parse_image(image_data):
    if isinstance(image_data, str):
        # If it's a file path, load the image
        return np.array(Image.open(image_data).convert("RGB"))
    elif isinstance(image_data, np.ndarray):
        # If it's already an array, ensure correct format
        if (
            image_data.dtype == np.uint8
            and image_data.ndim == 3
            and image_data.shape[2] == 3
        ):
            return image_data
    # Default to returning a random image
    return np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)


# Main code
# checkpoint_dir = pathlib.Path("/scratch/jihai/workspace/code/projects/robot_learning/outputs/train/2025-06-21/09-39-25_scoop_0620/checkpoints/90000")
checkpoint_dir = pathlib.Path(
    "/media/qtus/T7/checkpoints/pi0_jax/scoop_new_set_up/both_bowl/105000"
)

default_prompt = "unstack green_bowl and place it on left of red_bowl"

policy = Pi0JaxPolicy(model=None, config=_pi0_jax_config.Pi0JaxConfig())
# Use float32 instead of bfloat16 to avoid precision issues
model_instance = policy.load(
    _model.restore_params(checkpoint_dir / "params", dtype=jnp.float16)
)

norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", "assets")

task_cfg = XarmMobileDualPI0JaxTaskConfig()

policy = Pi0JaxPolicy(
    model_instance,
    transforms=[
        transforms.Normalize(norm_stats, use_quantiles=False),
        transforms.InjectDefaultPrompt(default_prompt),
        transforms.ResizeImages(224, 224),
        transforms.TokenizePrompt(
            tokenizer.PaligemmaTokenizer(48),
        ),
    ],
    output_transforms=[
        transforms.Unnormalize(norm_stats, use_quantiles=False),
    ],
    config=_pi0_jax_config.Pi0JaxConfig(),
    task=task_cfg,  # Pass the instantiated task config object
)

tokenizer = _tokenizer.PaligemmaTokenizer(48)
sensor_preprocessor = task_cfg.data_transform.sensor_preprocessor
dataset_postprocessor = task_cfg.data_transform.dataset_postprocessor
model_preprocessor = task_cfg.data_transform.model_preprocessor

# Get example data
example = make_xarm_example()

# Use PROMPT_PREFIX instead of "prompt" and make it a list for batch processing
example['prompt'] = [default_prompt]

if 'prompt' in example:
    # Get batch size
    batch_size = len(example['prompt'])

    # Process each prompt in the batch
    all_tokens = []
    all_masks = []

    for i in range(batch_size):
        # Get prompt for this batch item
        prompt = example['prompt'][i]
        if not isinstance(prompt, str):
            if hasattr(prompt, "item"):
                prompt = (
                    prompt.item()
                )  # Convert to string if needed
            else:
                prompt = str(prompt)

        # Tokenize the prompt
        tokens, masks = tokenizer.tokenize(prompt)
        # print("tokens shape: ", tokens.shape)
        # print("masks shape: ", masks.shape)
        all_tokens.append(tokens)
        all_masks.append(masks)

    # Stack into batch tensors and ensure correct data types
    example["tokenized_prompt"] = jnp.array(
        np.stack(all_tokens), dtype=jnp.int32
    )
    example["tokenized_prompt_mask"] = jnp.array(
        np.stack(all_masks), dtype=jnp.bool_
    )
    
    # Remove the original prompt key to avoid JAX processing string data
    del example['prompt']

normalizer = transforms.Normalize(norm_stats, use_quantiles=False)
# example = sensor_preprocessor(example, eval_mode=True)
example = normalizer(example)
# If example data doesn't contain necessary fields, manually create a complete example
if "state" not in example:
    print("Creating a complete example with required fields...")

    # Create image data
    example["image"] = {
        "base_0_rgb": parse_image(example["observation_images_right_eye"]),
        "left_wrist_0_rgb": parse_image(example["observation_images_left_wrist"]),
        "right_wrist_0_rgb": parse_image(example["observation_images_right_wrist"]),
        "chest_0_rgb": parse_image(example["observation_images_chest"]),
    }

    # Create image masks with correct shape
    example["image_mask"] = {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.True_,
        "right_wrist_0_rgb": np.True_,
        "chest_0_rgb": np.True_,
    }

    state_components = [
        example["observation_states_ee_pose_left"],
        example["observation_states_gripper_position_left"],
        example["observation_states_ee_pose_right"],
        example["observation_states_gripper_position_right"],
    ]
    example["state"] = np.concatenate(state_components, axis=-1)
    example["state"] = pad_to_dim(example["state"], 32)

# Run inference
start_time = time.time()

# Debug: print what's in the example dictionary
print("Keys in example before inference:")
for key, value in example.items():
    if isinstance(value, str):
        print(f"  {key}: (string) '{value}'")
    elif isinstance(value, dict):
        print(f"  {key}: (dict with keys: {list(value.keys())})")
    else:
        print(f"  {key}: {type(value)} shape={getattr(value, 'shape', 'N/A')}")

result, _ = policy.infer(example)

end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
print("result", result["actions"][0])
# past_action_chunk = action_without_normalization
# print(f"past_action_chunk first 5: {past_action_chunk[:5]}")
# # Run inference
# start_time = time.time()
# result, action_without_normalization = policy.infer_unified(
#     example,
#     past_action_chunk=None,
#     num_steps=10,
#     inference_delay=10,
#     prefix_attention_horizon=10,
#     prefix_attention_schedule="exp",
#     max_guidance_weight=5.0,
#     use_rtc=False,
#     warm_up=False,
# )
# end_time = time.time()
# print(f"Time 2 ken: {end_time - start_time} seconds")

# past_action_chunk = action_without_normalization
# print(f"past_action_chunk first 5: {past_action_chunk[:5]}")
# # For RTC, we need the actions in the same format as model expects
# # The policy.infer() output is already unnormalized, so we can use it directly
# past_action_chunk = pad_to_dim(past_action_chunk, 32)
# past_action_chunk = np.expand_dims(past_action_chunk, axis=0)
# num_steps = 10
# inference_delay = 10
# prefix_attention_horizon = 10
# prefix_attention_schedule = "exp"
# max_guidance_weight = 5.0
# # Define schedule mapping dictionary
# schedule_map = {"linear": 0, "exp": 1, "ones": 2, "zeros": 3}
# # Convert string schedule to integer using dictionary
# schedule_int = schedule_map.get(prefix_attention_schedule, 1)  #

# start_time = time.time()
# result, action_without_normalization = policy.infer_unified(
#     example,
#     past_action_chunk,
#     num_steps,  # Add num_steps parameter
#     inference_delay,
#     prefix_attention_horizon,
#     schedule_int,  # Use integer instead of string
#     max_guidance_weight,
#     use_rtc=True,
#     warm_up=False,
# )
# end_time = time.time()
# print(f"Time taken: {end_time - start_time} seconds")
# past_action_chunk = action_without_normalization
# print(f"past_action_chunk first 5: {past_action_chunk[:5]}")

# Free up memory
del policy