"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-07-14 12:43:20
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-07-14 12:57:36
FilePath: /code/projects/robot_learning/robot_learning/data_collection_dora/recorders.py
Description:
TODO: deprecate this. Left here for backward compatibility.
"""
import time
import os
import yaml
import shutil
from pathlib import Path
from common.utils.utils_fn import log_say
from common.skills.skill_metadata import SkillMetadata
from common.data_transform_fn import DataTransform
from common.dora_nodes.sensors.microphone.mic_usb_node import AudioRecorder
from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager


class LeRobotDatasetRecorder:
    def __init__(
        self,
        robot_name: str = "xarm_wsg",
        image_writer_threads: int = 16,
        video_encode_method: str = "ffmpeg",
        dataset_config: str | None = None,
        grounded_skill_path: str | None = None,
        resume_path: str | None = None,
        collector_name: str = "N/A",
        use_audio: bool = False,
        use_logging_say: bool = False,
        send_instruction: bool = False,
        preprocess_transform: DataTransform | None = None,  # TODO: make use of this.
        enable_svo2: bool = False
    ):
        """Manages the recording logics of a LeRobot dataset during data collection.

        Args:
            robot_name (str): The name of the robot. Defaults to "xarm_wsg".
            image_writer_threads (int): The number of threads for image writing. Defaults to 16.
            video_encode_method (str): The method for video encoding. Defaults to "ffmpeg".
            dataset_config (str | None): The path to the dataset config file. Defaults to None.
            grounded_skill_path (str | None): The path to the grounded skill. Defaults to None.
            resume_path (str | None): The path to the resume file. Defaults to None.
            collector_name (str): The name of the collector. Defaults to "N/A".
            use_audio (bool): Whether to use audio. Defaults to False.
            use_logging_say (bool): Whether to use logging say. Defaults to False.
            send_instruction (bool): Whether to send instruction. Defaults to False.
        """
        self.robot_name = robot_name
        self.image_writer_threads = image_writer_threads
        self.video_encode_method = video_encode_method
        self.collector_name = collector_name
        self.use_audio = use_audio
        self.use_logging_say = use_logging_say

        # Get dora graph path from environment
        self.dora_graph_path = os.getenv("DORA_GRAPH_PATH")
        print(
            f"[{robot_name}_recorder] DORA_GRAPH_PATH from env: {self.dora_graph_path}"
        )

        if self.dora_graph_path and dataset_config:
            # If path is relative, resolve it
            if not os.path.isabs(self.dora_graph_path):
                # First try relative to current working directory (where dora is run from)
                cwd_path = os.path.join(os.getcwd(), self.dora_graph_path)
                if os.path.exists(cwd_path):
                    self.dora_graph_path = cwd_path
                    print(
                        f"[{robot_name}_recorder] Found graph file in current directory: {self.dora_graph_path}"
                    )
                else:
                    # Fallback to dataset config directory
                    config_dir = os.path.dirname(os.path.abspath(dataset_config))
                    config_relative_path = os.path.join(
                        config_dir, self.dora_graph_path
                    )
                    if os.path.exists(config_relative_path):
                        self.dora_graph_path = config_relative_path
                        print(
                            f"[{robot_name}_recorder] Found graph file relative to config: {self.dora_graph_path}"
                        )
                    else:
                        print(
                            f"[{robot_name}_recorder] Graph file not found in either location"
                        )
                        print(f"[{robot_name}_recorder] Tried: {cwd_path}")
                        print(f"[{robot_name}_recorder] Tried: {config_relative_path}")

        print(f"[{robot_name}_recorder] Final dora_graph_path: {self.dora_graph_path}")
        if self.dora_graph_path:
            print(
                f"[{robot_name}_recorder] Dora graph file exists: {os.path.exists(self.dora_graph_path)}"
            )

        # Load dataset config
        if isinstance(dataset_config, str):
            with open(dataset_config, "r", encoding="utf-8") as f:
                self.dataset_config = yaml.safe_load(f)
        else:
            self.dataset_config = {}  # Initialize as empty dict if no config

        # Initialize dataset parameters
        self.task_id = self.dataset_config.get("task_id", "")
        self.fps = self.dataset_config.get("fps", 30)
        self.use_videos = self.dataset_config.get("use_videos", True)
        self.robot_type = self.dataset_config.get("robot_type", robot_name)
        self.features = self.dataset_config.get("features", {})
        self.repo_id = self.dataset_config.get("repo_id", "")

        # Initialize recording state
        self.episode_start = False
        self.terminate_episode = False
        self.episode_count = 0
        self.episode_saved = 0
        self.breakpoints_count = 0
        self.breakpoints_record = []
        self.skill_status = []
        self.skill_ids = self.dataset_config.get("skill_ids", [])
        self.grounded_skill_path = grounded_skill_path
        self.skill_sequence = []
        self.skill_index = 0

        # Initialize audio recorder if needed
        if self.use_audio:
            print(f"[{self.robot_name}_recorder] Using audio recorder.")
            self.audio_recorder = AudioRecorder()
        else:
            self.audio_recorder = None

        self.send_instruction = send_instruction
        if self.send_instruction:
            self.instruction = None
        self.enable_svo2 = enable_svo2

        # Initialize dataset
        self._initialize_dataset(resume_path)

    def _initialize_dataset(self, resume_path):
        if resume_path:
            # Resuming from a previous dataset.
            self.root = resume_path
            self.dataset = LeRobotDatasetManager(
                self.repo_id,
                self.root,
                local_files_only=True,
                tolerance_s=1e-3,
                debug_sampling=True,
                video_encode_method=self.video_encode_method,
                skill_sequence=self.skill_ids,
                grounded_skill_path=self.grounded_skill_path,
            )
            self.dataset.start_image_writer(num_threads=self.image_writer_threads)
            self.episode_saved = self.dataset.meta.info["total_episodes"]
            self.episode_count = self.episode_saved
            if self.enable_svo2:
                self.depth_folder = self.root / "depth"
                os.makedirs(self.depth_folder, exist_ok=True)
            print(
                f"[{self.robot_name}_recorder] Resuming from: {self.root} with {self.episode_saved} episodes saved."
            )
        else:
            self.root = self.dataset_config["root"].format(
                time.strftime("%Y-%m-%d_%H-%M-%S")
            )
            self.dataset = LeRobotDatasetManager.create(
                repo_id=self.repo_id,
                fps=self.fps,
                root=self.root,
                use_videos=self.use_videos,
                robot_type=self.robot_type,
                features=self.features,
                image_writer_threads=self.image_writer_threads,
                video_encode_method=self.video_encode_method,
                skill_sequence=self.skill_ids,
                grounded_skill_path=self.grounded_skill_path,
                dora_graph_path=self.dora_graph_path,  # Pass the graph path
            )
            self.episode_saved = 0
            self.episode_count = 0
            if self.enable_svo2:
                self.depth_folder = self.root / "depth"
                os.makedirs(self.depth_folder, exist_ok=True)

    def add_frame(self, obs_dict):
        """Add a frame to the current episode."""
        if not self.episode_start:
            return

        for key in obs_dict.keys():
            # Recover to original shape.
            obs_dict[key] = obs_dict[key].reshape(self.features[key]["shape"])

        obs_dict["task_id"] = str(self.task_id)
        if hasattr(self, "current_skill") and self.current_skill:
            obs_dict["skill_id"] = str(self.current_skill.skill_id)

        self.dataset.add_frame(obs_dict)
        self.breakpoints_count += 1

    def set_current_skill(self, skill_id: str):
        """Set the current skill ID."""
        # Load the skill metadata from YAML file
        if self.grounded_skill_path:
            skill_yaml_path = Path(self.grounded_skill_path) / f"{skill_id}.yaml"
            if skill_yaml_path.exists():
                self.current_skill = SkillMetadata.from_yaml(skill_yaml_path)
            else:
                raise FileNotFoundError(f"Skill YAML file not found: {skill_yaml_path}")
        else:
            raise ValueError("grounded_skill_path not provided")

        print(f"[{self.robot_name}_recorder] Current skill set to: {skill_id}")
        self.skill_sequence.append(skill_id)
        if self.episode_start:
            if self.skill_index != 0:
                self.add_breakpoint()
            self.skill_index += 1

    def toggle_recording(self):
        """Toggle recording state and handle episode start/stop."""
        if not self.episode_start and not self.terminate_episode:
            if self.episode_count > self.episode_saved:
                print(
                    f"[{self.robot_name}_recorder] Check episode count conflict: have you saved the previous episode?"
                )
                return False

            self.episode_count += 1
            print(
                f"[{self.robot_name}_recorder] Episode {self.episode_count - 1} started."
            )
            if self.use_logging_say:
                log_say(f"Episode {self.episode_count - 1} started.", play_sounds=True)

            if self.send_instruction:
                self.instruction = (
                    f"Episode {self.episode_count - 1} started."
                    + self.current_skill.instruction
                )

            if self.use_audio:
                audio_dir = self.dataset.root / "Audio"
                os.makedirs(audio_dir, exist_ok=True)
                self.audio_recorder.start()

        elif self.episode_start and not self.terminate_episode:
            print(
                f"[{self.robot_name}_recorder] Episode {self.episode_count - 1} stopped, please label the episode and save it."
            )
            if self.send_instruction:
                self.instruction = f"Episode {self.episode_count - 1} stopped, please label the episode and save it."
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

    def add_breakpoint(self):
        """Add a breakpoint and advance to next skill."""
        self.breakpoints_record.append(self.breakpoints_count)
        if self.use_logging_say:
            log_say(f"breakpoints record {self.breakpoints_count}.", play_sounds=True)

        # step to next skill
        # if not self.skills.running:
        #     self.skills.reset()
        # self.skills.tick()
        self.skill_status.append("smooth")  # TODO (C.C): handle skill status internally
        # if not isinstance(self.current_skill, SkillNode):
        #     raise ValueError(
        #         f"Current skill not a SkillNode not supported: {self.current_skill}"
        #     )
        print(f"[{self.robot_name}_recorder] skill_id: {self.current_skill.skill_id}")
        # TODO (C.C): why are these flags necessary?
        if self.send_instruction:
            self.instruction = self.current_skill.instruction

    def save_episode(self, episode_status):
        """Save the current episode with the given status."""
        if not self.episode_start and self.episode_count - 1 == self.episode_saved:
            if episode_status == "abort":
                self.dataset._wait_image_writer()
                self.dataset.clear_episode_buffer()
                self.episode_count -= 1
                print(
                    f"[{self.robot_name}_recorder] Episode {self.episode_count} abort."
                )
                if self.use_logging_say:
                    log_say(f"Episode {self.episode_count} abort.", play_sounds=True)
                if self.send_instruction:
                    self.instruction = f"Episode {self.episode_count} abort."
                self.breakpoints_count = 0
                self.breakpoints_record = []
                self.skill_sequence = []
                if self.use_audio:
                    audio_file_path = (
                        self.dataset.root
                        / "Audio"
                        / f"episode_{self.episode_count:06d}.wav"
                    )
                    if os.path.exists(audio_file_path):
                        os.remove(audio_file_path)
                        print(
                            f"[{self.robot_name}_recorder] Deleted audio file: {audio_file_path}"
                        )
                self.skill_index = 0
                self.skill_status = []
            else:
                if episode_status == "fail":
                    self.skill_status.append("fail")
                else:
                    self.skill_status.append("smooth")

                additional_metadata = {
                    "robot_name": self.robot_name,
                    "task_status": self.skill_status,
                    "collector_name": self.collector_name,
                    "breakpoints": self.breakpoints_record,
                    "skill_sequence": self.skill_sequence,
                }
                start_time = time.time()
                save_status = self.dataset.save_episode(
                    self.task_id,
                    encode_videos=False,
                    additional_metadata=additional_metadata,
                )
                end_time = time.time()
                print(
                    f"[{self.robot_name}_recorder] Episode {self.episode_count - 1} saved in {end_time - start_time} seconds."
                )
                if not save_status:
                    print(f"[{self.robot_name}_recorder] Episode not saved.")
                    if self.send_instruction:
                        self.instruction = f"Episode {self.episode_count} not saved."
                    self.dataset.clear_episode_buffer()
                    self.episode_count -= 1
                else:
                    self.episode_saved += 1
                    assert self.episode_saved == self.episode_count
                    print(
                        f"[{self.robot_name}_recorder] Episode {self.episode_count - 1} labeled as {episode_status}."
                    )
                    if self.use_logging_say:
                        log_say(
                            f"Episode {self.episode_saved - 1} labeled as {episode_status}.",
                            play_sounds=True,
                        )
                    print(
                        f"[{self.robot_name}_recorder] Episode {self.episode_saved - 1} saved."
                    )
                    # Handle SVO2 file copying if enabled
                    if self.enable_svo2:
                        # Calculate chunk index (3 digits)
                        chunk_idx = (self.episode_count - 1) // 1000
                        chunk_str = f"{chunk_idx:03d}"
                        
                        # Create chunk directory in depth folder if it doesn't exist
                        chunk_dir = self.depth_folder / f"chunk_{chunk_str}"
                        chunk_dir.mkdir(exist_ok=True)
                        
                        # Get the latest svo2 file from the source directory
                        svo2_dir = "svo2_data/"
                        print(f"[{self.robot_name}_recorder] svo2_dir Exist: {os.path.exists(svo2_dir)}")
                        if os.path.exists(svo2_dir):
                            svo2_files = [f for f in os.listdir(svo2_dir) if f.endswith('.svo2')]
                            if svo2_files:
                                latest_svo2 = max(svo2_files, key=lambda x: os.path.getctime(os.path.join(svo2_dir, x)))
                                source_path = os.path.join(svo2_dir, latest_svo2)
                                
                                # Create destination path with 6-digit episode number in the chunk directory
                                dest_path = chunk_dir / f"episode_{self.episode_count-1:06d}.svo2"
                                
                                # Copy the file
                                shutil.copy2(source_path, dest_path)
                                print(f"[{self.robot_name}_recorder] Copied SVO2 file to {dest_path}")
                    if self.send_instruction:
                        self.instruction = f"[Episode {self.episode_count - 1} labeled as {episode_status}."
                self.breakpoints_count = 0
                self.skill_index = 0
                self.breakpoints_record = []
                self.skill_sequence = []
                self.skill_status = []
        else:
            print(f"[{self.robot_name}_recorder] No episode to save.")
            if self.send_instruction:
                self.instruction = f"No episode to save."

    def cleanup(self):
        """Clean up resources and save any pending episode."""
        if self.episode_saved < self.episode_count:
            assert self.episode_saved == self.episode_count - 1
            self.episode_saved += 1
            self.dataset.save_episode(
                task=self.task_id,
                encode_videos=False,
                additional_metadata={
                    "robot_name": self.robot_name,
                    "task_status": "N/A",
                    "collector_name": self.collector_name,
                    "breakpoints": self.breakpoints_record,
                },
            )
            if self.send_instruction:
                self.instruction = f"[Episode saved: {self.episode_saved}"
            print(f"[{self.robot_name}_recorder] Episode saved: ", self.episode_saved)

        if self.use_audio:
            self.audio_recorder.close()

        print(
            f"[{self.robot_name}_recorder] Total Episodes saved: ", self.episode_saved
        )
        if self.send_instruction:
            self.instruction = f"[Total Episodes saved: {self.episode_saved}"
