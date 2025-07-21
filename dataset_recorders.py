"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-07-14 12:43:20
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-07-14 13:00:00
FilePath: /code/projects/robot_learning/robot_learning/data_collection_dora/dataset_recorders.py
Description:
- Refactored dataset recorder using the new config system. - v.07/14/2025
"""

import time
import os
import yaml
import shutil
import numpy as np
from typing import Dict
from pathlib import Path, List
from common.utils.utils_fn import log_say
from common.robot_setups import RobotSetupConfig
from common.data_types import DatasetEpisodeQuality
from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager


DEFAULT_DATASET_ROOT = "./data/dataset_{}/"


def parse_dora_graph_path(dora_graph_path: str, config_path: str) -> str:
    if not os.path.isabs(dora_graph_path):
        # First try relative to current working directory (where dora is run from)
        cwd_path = os.path.join(os.getcwd(), dora_graph_path)
        if os.path.exists(cwd_path):
            dora_graph_path = cwd_path
            print(
                f"[dataset_recorder] Found graph file in current directory: {dora_graph_path}"
            )
        else:
            # Fallback to dataset config directory
            config_dir = os.path.dirname(os.path.abspath(config_path))
            config_relative_path = os.path.join(
                config_dir, dora_graph_path
            )
            if os.path.exists(config_relative_path):
                dora_graph_path = config_relative_path
                print(
                    f"[dataset_recorder] Found graph file relative to config: {dora_graph_path}"
                )
            else:
                raise FileNotFoundError(
                    "[dataset_recorder] Graph file not found in either location."
                )
    return dora_graph_path


def get_episode_quality(skill_quality_list: List[str]) -> str:
    """
    Determine the overall episode quality from a list of skill qualities.
    1. If all are 'smooth', return 'smooth'.
    2. If 'smooth' or 'corrected' exists but not all, return 'corrected'.
    3. If 'N/A' exists, return 'N/A'.
    4. If 'fail' exists, return 'fail'.
    5. If only 'abort' exists, return 'abort'.
    """
    if not skill_quality_list:
        return "N/A"
    unique_qualities = set(skill_quality_list)
    
    # 5. If only 'abort' exists, return 'abort'.
    if unique_qualities == {"abort"}:
        return "abort"
    elif unique_qualities == {"smooth"}:
        return "smooth"
    # 4. If 'fail' exists, return 'fail'.
    elif "N/A" in unique_qualities:
        return "N/A"
    elif "smooth" in unique_qualities or "corrected" in unique_qualities:
        return "corrected"
    elif "fail" in unique_qualities:
        return "fail"
    else:
        raise ValueError(f"Invalid skill quality list: {skill_quality_list}")


class LeRobotDatasetRecorder:
    def __init__(
        self,
        robot_type: str,  # Use this to determine the task setup config.
        root: str | None = None,
        use_videos: bool = True,
        image_writer_threads: int = 16,
        video_encode_method: str = "ffmpeg",
        skill_config_path: str | None = None,  # TODO: Change this to task_graph_id.
        skill_library_path: str | None = None,
        # resume_path: str | None = None,
        collector_name: str = "N/A",
        use_audio: bool = False,
        use_logging_say: bool = False,
        send_instruction: bool = False,
        enable_svo2: bool = False,
        task_id: str = "",
        fps: int = 30,
        repo_id: str = "dataset/unamed_dataset",
    ):
        """Manages the recording logics of a LeRobot dataset during data collection.

        Args:
            robot_type (str): The name of the robot. Defaults to "xarm_wsg".
            image_writer_threads (int): The number of threads for image writing. Defaults to 16.
            video_encode_method (str): The method for video encoding. Defaults to "ffmpeg".
            dataset_config (str | None): The path to the dataset config file. Defaults to None.
            skill_library_path (str | None): The path to the grounded skill. Defaults to None.
            resume_path (str | None): The path to the resume file. Defaults to None.
            collector_name (str): The name of the collector. Defaults to "N/A".
            use_audio (bool): Whether to use audio. Defaults to False.
            use_logging_say (bool): Whether to use logging say. Defaults to False.
            send_instruction (bool): Whether to send instruction. Defaults to False.
        """
        self.robot_type = robot_type
        self.image_writer_threads = image_writer_threads
        self.video_encode_method = video_encode_method
        self.collector_name = collector_name
        self.use_audio = use_audio
        self.use_logging_say = use_logging_say
        self.enable_svo2 = enable_svo2
        # Get dora graph path from environment
        self.dora_graph_path = os.getenv("DORA_GRAPH_PATH")
        print(
            f"[{robot_type}_recorder] DORA_GRAPH_PATH from env: {self.dora_graph_path}"
        )

        # Resolve absolute path. TODO: Make this a util function.
        if self.dora_graph_path and skill_config_path:
            # If path is relative, resolve it
            self.dora_graph_path = parse_dora_graph_path(self.dora_graph_path, skill_config_path)
        print(f"[{robot_type}_recorder] Final dora_graph_path: {self.dora_graph_path}")

        # Initialize dataset parameters
        self.task_id = task_id

        # Initialize task setup config from the robot type used.
        self.task_setup_config = RobotSetupConfig.get_task_config(robot_type)
        print(f"[dataset_recorder] Using task setup from {robot_type}.")

        self.raw_features = {
            **self.task_setup_config.sensor_features,
            **self.task_setup_config.actions,
        }  # To reshape the flattened sensor data.
        self.sensor_preprocessor = (
            self.task_setup_config.data_transform.sensor_preprocessor
        )  # To preprocess the sensor data.

        # Initialize recording state
        self.episode_start = False
        # self.terminate_episode = False
        self.episode_count = 0
        self.episode_saved = 0
        self.episode_frame_count = 0

        # ==============================
        # Define chunk labels
        # ==============================
        # 1. Skill labels
        self.episode_skill_labels = {
            "skill_sequence": [],
            "skill_quality": [],
            "breakpoints": [],
        }
        # self.skill_breakpoints = []  # Record the frame count of breakpoints.
        # self.skill_qualities = []
        # self.skill_sequence = []
        # ==============================
        # End of chunk labels
        # ==============================

        # Log current skill id and skill instruction.
        self.current_skill_id = None
        self.current_skill_instruction = None

        # Initialize audio recorder if needed
        if self.use_audio:
            from common.dora_nodes.sensors.microphone.mic_usb_node import AudioRecorder
            print(f"[{self.robot_type}_recorder] Using audio recorder.")
            self.audio_recorder = AudioRecorder()
        else:
            self.audio_recorder = None

        self.send_instruction = send_instruction
        if self.send_instruction:
            self.data_collection_instruction = "Preset"

        # Generate the dataset.
        # TODO: Rename this to skill config.
        # TODO: In the future, use task_id to identify the skill conbination.
        # Also need to get rid of the skill components in the recorder.
        if isinstance(skill_config_path, str):
            with open(skill_config_path, "r", encoding="utf-8") as f:
                self.skill_config = yaml.safe_load(f)
        else:
            self.skill_config = {}  # Initialize as empty dict if no config
        self.skill_ids = self.skill_config.get("skill_ids", [])

        assert skill_library_path is not None
        self.skill_library_path = skill_library_path

        if root is not None and os.path.exists(root):
            # Resuming from a previous dataset.
            self.root = Path(root)
            self.dataset = LeRobotDatasetManager(
                repo_id,
                self.root,
                local_files_only=True,
                tolerance_s=1e-3,
                debug_sampling=True,
                video_encode_method=self.video_encode_method,
                skill_sequence=self.skill_ids,
                skill_library_path=self.skill_library_path,
            )
            self.dataset.start_image_writer(num_threads=self.image_writer_threads)
            self.episode_saved = self.dataset.meta.info["total_episodes"]
            self.episode_count = self.episode_saved
            print(
                f"[{self.robot_type}_recorder] Resuming from: {self.root} with {self.episode_saved} episodes saved."
            )
        else:
            self.root = (
                Path(root)
                if root is not None
                else Path(DEFAULT_DATASET_ROOT.format(time.strftime("%Y-%m-%d_%H-%M-%S")))
            )
            dataset_features = self.task_setup_config.dataset_features
            print(f"[dataset_recorder] dataset_features: {dataset_features}")
            self.dataset = LeRobotDatasetManager.create(
                repo_id=repo_id,
                fps=fps,
                root=self.root,
                use_videos=use_videos,
                robot_type=robot_type,
                features=dataset_features,  # TODO: Test this.
                image_writer_threads=self.image_writer_threads,
                video_encode_method=self.video_encode_method,
                skill_sequence=self.skill_ids,
                skill_library_path=self.skill_library_path,
                dora_graph_path=self.dora_graph_path,  # Udpate: Graph logging.
            )
            # - if episode_count = episode_saved + 1 , a new episode is started and yet to be saved.
            # - if episode_count = episode_saved, the dataset is ready to be saved.
            self.episode_saved = 0  # Number of episodes saved.
            self.episode_count = 0  # Number of epsiode started.
        if self.enable_svo2:
            # This should be handled by the dataset manager.
            self.depth_folder = self.root / "depth"
            os.makedirs(self.depth_folder, exist_ok=True)

    def add_frame(self, obs_dict: Dict[str, np.ndarray]):
        """Add a frame to the current episode."""
        if not self.episode_start:
            return
        for key in obs_dict.keys():
            # Recover to original shape.
            obs_dict[key] = obs_dict[key].reshape(self.raw_features[key].shape)
            # print(f"[lerobotdataset_recorder] reshape {key} to {self.sensor_features[key].shape}")
        obs_dict = self.sensor_preprocessor(obs_dict)
        # for key, value in obs_dict.items():
        #     print(f"[dataset_recorder] Saved {key}: {value.shape}")
        obs_dict["task_id"] = str(self.task_id)
        assert self.current_skill_id is not None
        obs_dict["skill_id"] = str(self.current_skill_id)
        # obs_dict["skill_instruction"] = str(self.current_skill_instruction)
        self.dataset.add_frame(obs_dict)
        self.episode_frame_count += 1

    def set_current_skill(self, skill_id: str, skill_instruction: str):
        """Set the current skill ID."""
        self.current_skill_id = skill_id
        self.current_skill_instruction = skill_instruction
        if self.episode_start:
            if len(self.episode_skill_labels["skill_sequence"]) > 0:
                self.add_skill_breakpoint()
            print(f"[{self.robot_type}_recorder] Set skill as: {skill_id} {skill_instruction}")
            self.episode_skill_labels["skill_sequence"].append(skill_id)
        else:
            # This is for setting the initial skill id.
            print(f"[{self.robot_type}_recorder] Set Initial skill as: {skill_id} {skill_instruction}")
            self.episode_skill_labels["skill_sequence"] = [skill_id]

    def toggle_recording(self):
        """Toggle recording state and handle episode start/stop."""
        if not self.episode_start:
            if len(self.episode_skill_labels["skill_sequence"]) == 0:
                print(f"[{self.robot_type}_recorder] No initial skill id set. Skipping episode start.")
                if self.send_instruction:
                    self.data_collection_instruction = (
                        f"No initial skill id set."
                    )
                return False
            # TODO: remove these sanity checks.
            assert len(self.episode_skill_labels["skill_sequence"]) == 1, f"Initial skill id is not set. Current skill label: {self.episode_skill_labels}"
            assert self.episode_skill_labels["skill_sequence"][0] == self.current_skill_id, f"Initial skill id is not set. Current skill label: {self.episode_skill_labels}"
            assert len(self.episode_skill_labels["skill_quality"]) == 0, f"Current skill label: {self.episode_skill_labels}"
            assert len(self.episode_skill_labels["breakpoints"]) == 0, f"Current skill label: {self.episode_skill_labels}"

            if self.episode_count > self.episode_saved:
                # Potentially an unsaved episode.
                print(
                    f"[{self.robot_type}_recorder] Check episode count conflict: have you saved the previous episode?"
                )
                return False
            self.episode_count += 1  # Record number of episodes, not index of episodes.
            print(
                f"[{self.robot_type}_recorder] Episode {self.episode_count - 1} started."
            )
            if self.use_logging_say:
                log_say(f"Episode {self.episode_count - 1} started.", play_sounds=True)

            if self.send_instruction:
                self.data_collection_instruction = (
                    f"Episode {self.episode_count - 1} started."
                    + self.current_skill_instruction
                )

            if self.use_audio:
                audio_dir = self.dataset.root / "Audio"
                os.makedirs(audio_dir, exist_ok=True)
                self.audio_recorder.start()

        elif self.episode_start:
            if self.episode_frame_count == 0:
                self.episode_count -= 1
                print(
                    f"[{self.robot_type}_recorder] No frame recorded."
                )
            else:
                print(
                    f"[{self.robot_type}_recorder] Episode {self.episode_count - 1} stopped, please label the episode and save it."
                )
                if self.send_instruction:
                    self.data_collection_instruction = f"Episode {self.episode_count - 1} stopped, please label the episode and save it."
                if self.use_audio:
                    audio_dir = self.dataset.root / "Audio"
                    os.makedirs(audio_dir, exist_ok=True)
                    self.audio_recorder.stop_recording(
                        audio_dir / f"episode_{self.episode_count - 1:06d}.wav"
                    )
                if self.use_logging_say:
                    log_say(
                        f"Episode {self.episode_count - 1} stopped, please label it.",
                        play_sounds=True,
                    )

        self.episode_start = not self.episode_start
        return self.episode_start

    def add_skill_breakpoint(self, quality: str = "smooth"):
        self.episode_skill_labels["breakpoints"].append(self.episode_frame_count)
        if self.use_logging_say:
            log_say(f"breakpoints record {self.episode_frame_count}.", play_sounds=True)
        self.episode_skill_labels["skill_quality"].append(quality)  # TODO (C.C): handle skill status internally
        print(f"[{self.robot_type}_recorder] skill_id: {self.current_skill_id}")
        if self.send_instruction:
            self.data_collection_instruction = self.current_skill_instruction

    def _abort_episode(self):
        self.dataset._wait_image_writer()
        self.dataset.clear_episode_buffer()
        if self.use_audio:
            # TODO: Move this inside of the dataset_manager!
            audio_file_path = (
                self.dataset.root
                / "Audio"
                / f"episode_{self.episode_count:06d}.wav"
            )
            if os.path.exists(audio_file_path):
                os.remove(audio_file_path)
                print(
                    f"[{self.robot_type}_recorder] Deleted audio file: {audio_file_path}"
                )
        self.episode_count -= 1
        print(
            f"[{self.robot_type}_recorder] Episode {self.episode_count} abort."
        )

    def save_episode(self, quality: str):
        assert quality in DatasetEpisodeQuality._value2member_map_, \
            f"Invalid quality: {quality}. Valid qualities: {DatasetEpisodeQuality._value2member_map_.keys()}"
        """Save the current episode with the given status."""
        if not self.episode_start and self.episode_count - 1 == self.episode_saved:
            # If an episode has started:
            if self.episode_frame_count == 0:
                # If no frame is recorded, abort the episode.
                self._abort_episode()
                print(f"[{self.robot_type}_recorder] No frame recorded.")
                if self.send_instruction:
                    self.data_collection_instruction = "No frame recorded."
            elif quality == DatasetEpisodeQuality.ABORT:
                # If the episode is aborted, abort the episode.
                self._abort_episode()
                if self.use_logging_say:
                    log_say(f"Episode {self.episode_count} abort.", play_sounds=True)
                if self.send_instruction:
                    self.data_collection_instruction = f"Episode {self.episode_count} abort."
            else:
                # If the episode is valid, save the episode.
                self.episode_skill_labels["skill_quality"].append(quality)

                # Determine the quality of the entire episode.
                if quality == DatasetEpisodeQuality.UNLABELLED:
                    episode_quality = DatasetEpisodeQuality.UNLABELLED.value
                elif all(
                    label == DatasetEpisodeQuality.SMOOTH
                    for label in self.episode_skill_labels["skill_quality"]
                ):
                    episode_quality = DatasetEpisodeQuality.SMOOTH.value
                else:
                    episode_quality = DatasetEpisodeQuality.CORRECTED.value

                # Prepare additional metadata.
                additional_metadata = {
                    "robot_type": self.robot_type,
                    "quality": episode_quality,
                    "collector_name": self.collector_name,
                    "collection_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "frame_labels": {
                        "skill": self.episode_skill_labels,
                    }
                }

                # Save the episode.
                save_status = self.dataset.save_episode(
                    self.task_id,
                    encode_videos=False,
                    additional_metadata=additional_metadata,
                )

                # If the episode is not saved, clear the episode buffer and decrement the episode count.
                if not save_status:
                    print(f"[{self.robot_type}_recorder] Episode not saved.")
                    if self.send_instruction:
                        self.data_collection_instruction = f"Episode {self.episode_count} not saved."
                    self.dataset.clear_episode_buffer()
                    self.episode_count -= 1
                else:
                    self.episode_saved += 1
                    assert self.episode_saved == self.episode_count
                    print(
                        f"[{self.robot_type}_recorder] Episode {self.episode_count - 1} labeled as {quality}."
                    )
                    if self.enable_svo2:
                        # TODO: May put this in the dataset class?
                        # Calculate chunk index (3 digits)
                        chunk_idx = (self.episode_count - 1) // 1000
                        chunk_str = f"{chunk_idx:03d}"
                        
                        # Create chunk directory in depth folder if it doesn't exist
                        chunk_dir = self.depth_folder / f"chunk_{chunk_str}"
                        chunk_dir.mkdir(exist_ok=True)
                        
                        # Get the latest svo2 file from the source directory
                        svo2_dir = "svo2_data/"
                        print(f"[{self.robot_type}_recorder] svo2_dir Exist: {os.path.exists(svo2_dir)}")
                        if os.path.exists(svo2_dir):
                            svo2_files = [f for f in os.listdir(svo2_dir) if f.endswith('.svo2')]
                            if svo2_files:
                                latest_svo2 = max(svo2_files, key=lambda x: os.path.getctime(os.path.join(svo2_dir, x)))
                                source_path = os.path.join(svo2_dir, latest_svo2)
                                
                                # Create destination path with 6-digit episode number in the chunk directory
                                dest_path = chunk_dir / f"episode_{self.episode_count-1:06d}.svo2"
                                
                                # Copy the file
                                shutil.copy2(source_path, dest_path)
                                print(f"[{self.robot_type}_recorder] Copied SVO2 file to {dest_path}")
                    if self.use_logging_say:
                        log_say(
                            f"Episode {self.episode_saved - 1} labeled as {quality}.",
                            play_sounds=True,
                        )
                    print(
                        f"[{self.robot_type}_recorder] Episode {self.episode_saved - 1} saved."
                    )
                    if self.send_instruction:
                        self.data_collection_instruction = f"[Episode {self.episode_count - 1} labeled as {quality}."
            self.episode_frame_count = 0
            self.episode_skill_labels = {
                "skill_sequence": [],
                "skill_quality": [],
                "breakpoints": [],
            }
        else:
            # If no episode is started, print a message.
            print(f"[{self.robot_type}_recorder] No episode to save.")
            if self.send_instruction:
                self.data_collection_instruction = "No episode to save."

    def cleanup(self):
        """
        Clean up resources and save any episode pending to be saved / unlabelled.
        """
        self.episode_start = False
        if self.episode_saved < self.episode_count:
            assert self.episode_saved == self.episode_count - 1
            self.save_episode(quality="N/A")
            if self.send_instruction:
                self.data_collection_instruction = f"[Episode {self.episode_saved} saved but unlabelled."
            print(f"[{self.robot_type}_recorder] Episode {self.episode_saved} saved but unlabelled.")

        if self.use_audio:
            self.audio_recorder.close()

        print(
            f"[{self.robot_type}_recorder] Total Episodes saved: ", self.episode_saved
        )
        if self.send_instruction:
            self.data_collection_instruction = f"[Total Episodes saved: {self.episode_saved}"
