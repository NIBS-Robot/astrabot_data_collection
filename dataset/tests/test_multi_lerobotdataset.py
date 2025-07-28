"""
Test the multi-dataset config.

python -m common.dataset.tests.test_multi_lerobotdataset\
    --datasets='[{"repo_id": "lerobot_dataset", "root": "/scratch/hsy/datasets/pack_pink_box_to_bag/"}]'
"""


from common.dataset.dataset_configs import TrainLeRobotMultiDatasetConfig
from policy_learning.dataset.lerobot_dataset_training import LeRobotMultiDataset
from policy_learning.config import parser
import logging

# Set logging level to debug.
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


@parser.wrap()
def main(cfg: TrainLeRobotMultiDatasetConfig):
    print(cfg)
    dataset = cfg.build(
        dataset_postprocess=None,
        n_obs_steps=1,
        action_horizon=50,
        sample_fps=15,
        use_relative_action=True,
        action_relative_to_pose={
            "action_left": "observation_states_ee_pose_left",
            "action_right": "observation_states_ee_pose_right",
        },
        long_horizon_training=True,
    )
    # print(dataset)
    # for dataset in dataset.datasets:
    #     dataset.query_parquet_only = True  # For faster debugging.
    for i in range(len(dataset)):
        # logger.info(f"[LerobotMultiDataset] Item {i}: {dataset[i]}")
        data = dataset[i]


if __name__ == "__main__":
    main()