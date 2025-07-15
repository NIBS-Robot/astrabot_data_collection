'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-04-05 21:20:39
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-10 05:47:19
FilePath: /code/policy_learning_pipline/robot_learning/deployment/test/test_pi0.py
Description: 
'''
from openpi.policies import droid_policy
from openpi.policies import xarm_dual_policy
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config

# DROID
config = _config.get_config("pi0_fast_droid")
checkpoint_dir = download.maybe_download("s3://openpi-assets/checkpoints/pi0_fast_droid")

# Create a trained policy.
policy = _policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference on a dummy example. This example corresponds to observations produced by the DROID runtime.
example = droid_policy.make_droid_example()
result = policy.infer(example)

# Delete the policy to free up memory.
del policy

print("Result:", result)
print("Actions shape:", result["actions"].shape)

# XARM_DUAL
config = _config.get_config("pi0_xarm_dual")
checkpoint_dir = "/media/qtus/T7/checkpoints/pi0_jax/pose/27000"

# Create a trained policy.
policy = _policy_config.create_trained_policy(config, 
                                              checkpoint_dir, 
                                              default_prompt="Pour the breans from the cup to the target, and place the cup on the holder")
                                            
# Run inference on a dummy example. This example corresponds to observations produced by the DROID runtime.
example = xarm_dual_policy.make_xarm_example()
print(f"[Test Pi0] Example: {example}")
for key, value in example.items():
    print(f"{key}: {value.shape}")
result = policy.infer(example)

# Delete the policy to free up memory.
del policy

print("Result:", result)
print("Actions shape:", result["actions"].shape)