from robot_learning.policy.factory import make_policy
import argparse
from robot_learning.policy.common.policy_configs import PreTrainedConfig
from robot_learning.utils.utils import init_logging
import logging
from robot_learning.dataset.lerobot_utils.utils import init_dummy_features
from robot_learning.utils.pytorch_util import dict_apply


def test_load_pretrained_policy(ckpt_path: str):
    # Load policy
    policy_cfg = PreTrainedConfig.from_pretrained(
        pretrained_name_or_path=ckpt_path
    )
    policy_cfg.pretrained_path = ckpt_path
    policy = make_policy(
        policy_cfg,
        device="cuda",
        ds_meta=None,
        task_cfg=None,
        # env_cfg=None,
        use_compile=False,
    )
    policy.eval()
    # Get a dummy input and output
    dummy_batch = init_dummy_features(
        policy.config.input_features,
        is_tensor=True,
        batch_size=1,
        steps=2,
    )
    batch = dict_apply(dummy_batch, lambda x: x.to("cuda"))

    output = policy.predict_action(batch)
    predicted_action = output.action
    logging.info(f"Predicted action shape: {predicted_action.shape}")


if __name__ == "__main__":
    init_logging()
    # --ckpt_path
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    args = parser.parse_args()
    test_load_pretrained_policy(args.ckpt_path)
    
