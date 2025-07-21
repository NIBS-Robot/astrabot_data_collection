from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager


if __name__ == "__main__":
    root = "/scratch/nas/datasets/xarm_dual/package_glasses/"
    dataset = LeRobotDatasetManager(
        repo_id="dataset/unamed_dataset",
        root=root,
    )
    print(dataset)
