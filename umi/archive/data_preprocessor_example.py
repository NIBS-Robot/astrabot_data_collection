"""
Example script showing how to use OfflineDatasetAligner for different scenarios.
"""

from pathlib import Path
from robot_data_collection.dataset.offline_dataset_aligner import OfflineDatasetAligner


def example_basic_alignment():
    """
    Basic example: Align data with standard file structure.

    Expected directory structure:
    source_data/
    ├── episodes.jsonl
    ├── episode_000000.mp4
    ├── episode_000000.parquet
    ├── episode_000001.mp4
    ├── episode_000001.parquet
    └── ...
    """
    aligner = OfflineDatasetAligner(
        source_root="./source_data",
        output_root="./output_dataset",
        robot_type="xarm_dual",  # Your robot type
        repo_id="dataset/my_aligned_dataset",
        fps=30,
        max_time_diff_ms=50.0,  # Maximum 50ms difference allowed
    )

    aligner.process_all_episodes()


def example_custom_file_patterns():
    """
    Example with custom file naming patterns.

    If your files are named differently:
    - videos: video_ep0.mp4, video_ep1.mp4, ...
    - states: states_ep0.parquet, states_ep1.parquet, ...
    """
    aligner = OfflineDatasetAligner(
        source_root="./my_data",
        output_root="./aligned_output",
        robot_type="xarm_dual",
        repo_id="dataset/custom_named",
        fps=30,
    )

    aligner.process_all_episodes(
        video_pattern="video_ep{episode_index}.mp4",
        parquet_pattern="states_ep{episode_index}.parquet",
    )


def example_high_frequency_data():
    """
    Example for high-frequency data collection (e.g., 50Hz).
    """
    aligner = OfflineDatasetAligner(
        source_root="./high_freq_data",
        output_root="./output_50hz",
        robot_type="xarm_dual",
        repo_id="dataset/high_freq_aligned",
        fps=50,  # Higher frequency
        max_time_diff_ms=20.0,  # Stricter alignment threshold
    )

    aligner.process_all_episodes()


def example_multi_camera():
    """
    Example handling multiple camera streams.

    Note: You'll need to modify the aligner to handle multiple video files per episode.
    This is a template showing the concept.
    """
    # TODO: Extend OfflineDatasetAligner to support multiple video streams
    # For now, you would need to:
    # 1. Modify _extract_video_frames to accept camera key
    # 2. Update process_episode to loop over multiple video files
    # 3. Update video_pattern to include camera key

    pass


def example_with_validation():
    """
    Example with data quality validation during alignment.
    """
    aligner = OfflineDatasetAligner(
        source_root="./source_data",
        output_root="./validated_output",
        robot_type="xarm_dual",
        repo_id="dataset/validated_dataset",
        fps=30,
        max_time_diff_ms=50.0,
    )

    # Process with stricter validation
    # The aligner will skip frames with alignment errors > max_time_diff_ms
    aligner.process_all_episodes()

    print("\nValidation tips:")
    print("- Check console warnings for large time differences")
    print("- Review dropped frames count for each episode")
    print("- Consider adjusting max_time_diff_ms if too many frames dropped")


if __name__ == "__main__":
    # Run the basic example
    print("Running basic alignment example...")
    print("Modify paths and robot_type as needed for your data.")

    # Uncomment the example you want to run:
    # example_basic_alignment()
    # example_custom_file_patterns()
    # example_high_frequency_data()
    # example_with_validation()
