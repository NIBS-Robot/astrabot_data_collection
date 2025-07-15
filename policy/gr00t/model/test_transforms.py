from robot_learning.policy.gr00t.model.gr00t_transforms import GR00TDataProcessingTransform
import torch
import numpy as np
import time

transform = GR00TDataProcessingTransform(
    max_state_dim=64,
    max_action_dim=32,
    state_horizon=1,
    action_horizon=16,
    embodiment_tag="new_embodiment",
    video_concat_order=[],
    # language_dropout_prob=0.0,
    # default_instruction="Perform the default behavior."
)


fake_batch = {
    "task": ["123"],
    "observation_states": torch.randn(1, 34, dtype=torch.float64),
    "action": torch.randn(16, 16, dtype=torch.float64),
    "video": np.random.randint(0, 255, (1, 3, 224, 224, 3), dtype=np.uint8),
}

start_time = time.time()
result = transform.apply_single(fake_batch, eval_mode=False)
end_time = time.time()
print(f"Time taken to create fake batch: {end_time - start_time} seconds")