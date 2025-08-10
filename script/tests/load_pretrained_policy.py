'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-09 22:40:35
LastEditors: Zhexin Shen jefferyshen1015@gmail.com
LastEditTime: 2025-08-09 23:56:42
FilePath: /rndcode/projects/policy_learning/script/tests/load_pretrained_policy.py
Description: 

'''
import argparse
from robot_common.utils.utils_fn import init_logging
from policy_learning.policy import PreTrainedConfig
from policy_learning.policy.factory import make_training_policy
from pathlib import Path
import os

parser = argparse.ArgumentParser()
parser.add_argument("--pretrained_path", type=str, required=True)
parser.add_argument("--device", type=str, default="cuda:0")
args = parser.parse_args()


def main():
    
    pretrained_path = Path(args.pretrained_path)
    # pretrained_config_path = pretrained_path / "config.json"
    cfg = PreTrainedConfig.from_pretrained(pretrained_path)
    cfg.pretrained_path = pretrained_path
    print('--------------------------------')
    print(cfg)
    policy, ema = make_training_policy(
        cfg,
        device=args.device,
        dataset_stats=None,
        robot_setup=None,
        use_compile=False,
        use_ema=False,
        resume=False,
    )
    print('--------------------------------')
    print(policy)
    # Check the dtype of the data inside of the normalizer:
    normalizer = policy.normalizer.params_dict
    for k, v in normalizer.items():
        print(k, v)
    return


if __name__ == "__main__":
    init_logging()
    main()