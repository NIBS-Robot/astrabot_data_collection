import unittest
import os
import shutil
import logging
from pathlib import Path
from robot_learning.data_collection_dora.recorders import LeRobotDatasetRecorder
from robot_learning.planning.bt import SkillNode
from robot_learning.planning.skill.skill_metadata import SkillMetadata
import torch


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class TestRecorder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up logging for the entire test class"""
        logger.info("Starting Recorder Tests Suite")
        logger.info("=" * 50)
        # Store all created test directories for cleanup
        cls.test_dirs = set()
        cls.base_test_dir = Path("test_dataset")

    def setUp(self):
        """Set up test environment before each test"""
        logger.info("-" * 50)
        logger.info(f"Setting up test: {self._testMethodName}")

        # Create a temporary test directory with test name
        self.test_dir = self.__class__.base_test_dir / self._testMethodName
        os.makedirs(self.test_dir, exist_ok=True)
        # Add to class-level set of test directories
        self.__class__.test_dirs.add(str(self.test_dir))
        logger.info(f"Created test directory at: {self.test_dir}")

        # Set up grounded skills path
        self.grounded_skills_path = "../../../planning/skill/ui/grounded_skills"

        # Create a basic dataset config
        self.dataset_config = {
            "robot_type": "xarm_mobile_dual",
            "repo_id": "qg_dataset/xarm_mobile_dual_pour",
            "root": str(self.test_dir / "{}"),  # Will append timestamp
            "fps": 30,
            "use_videos": True,
            "features": {
                "observation_images_right_eye": {
                    "dtype": "video",
                    "shape": [480, 640, 3],
                    "names": ["height", "width", "channel"],
                    "hz": 30,
                },
                "observation_images_left_wrist": {
                    "dtype": "video",
                    "shape": [480, 640, 3],
                    "names": ["height", "width", "channel"],
                    "hz": 30,
                },
                "observation_images_right_wrist": {
                    "dtype": "video",
                    "shape": [480, 640, 3],
                    "names": ["height", "width", "channel"],
                    "hz": 30,
                },
                "observation_states_ee_pose_left": {
                    "dtype": "float32",
                    "shape": [9],
                    "raw_shape": [6],
                    "rep": "rotation_6d",
                    "from_rep": "euler",
                    "names": ["x", "y", "z", "a11", "a12", "a13", "a21", "a22", "a23"],
                    "hz": 50,
                },
                "observation_states_joint_angle_left": {
                    "dtype": "float32",
                    "shape": [7],
                    "names": None,
                    "hz": 50,
                },
                "observation_states_gripper_position_left": {
                    "dtype": "float32",
                    "shape": [1],
                    "names": None,
                    "hz": 50,
                },
                "observation_states_ee_pose_right": {
                    "dtype": "float32",
                    "shape": [9],
                    "raw_shape": [6],
                    "rep": "rotation_6d",
                    "from_rep": "euler",
                    "names": ["x", "y", "z", "a11", "a12", "a13", "a21", "a22", "a23"],
                    "hz": 50,
                },
                "observation_states_joint_angle_right": {
                    "dtype": "float32",
                    "shape": [7],
                    "names": None,
                    "hz": 50,
                },
                "observation_states_gripper_position_right": {
                    "dtype": "float32",
                    "shape": [1],
                    "names": None,
                    "hz": 50,
                },
                "action_left": {
                    "dtype": "float32",
                    "shape": [10],
                    "raw_shape": [7],
                    "rep": "rotation_6d",
                    "from_rep": "euler",
                    "names": [
                        "x",
                        "y",
                        "z",
                        "a11",
                        "a12",
                        "a13",
                        "a21",
                        "a22",
                        "a23",
                        "gripper",
                    ],
                    "hz": 75,
                },
                "action_right": {
                    "dtype": "float32",
                    "shape": [10],
                    "raw_shape": [7],
                    "rep": "rotation_6d",
                    "from_rep": "euler",
                    "names": [
                        "x",
                        "y",
                        "z",
                        "a11",
                        "a12",
                        "a13",
                        "a21",
                        "a22",
                        "a23",
                        "gripper",
                    ],
                    "hz": 75,
                },
                "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                "skill_id": {"dtype": "string", "shape": [1], "names": None},
                "task_id": {"dtype": "string", "shape": [1], "names": None},
            },
            "task_id": "xarm_mobile_dual:serve_pasta",
            "skill_ids": [
                "xarm_mobile_dual.unstack_and_place_8e4917bd",
                "xarm_mobile_dual.scoop_food_to_bowl_d7b1471b",
                "xarm_mobile_dual.place_bowl_on_plate_e5159b2f",
                "xarm_mobile_dual.recover_bowl_b2bff309",
                "xarm_mobile_dual.stack_bowl_1401152c",
            ],
        }
        logger.info("Created test dataset configuration")

    def tearDown(self):
        """Clean up after each test"""
        logger.info(f"Completed test: {self._testMethodName}")

        # Clean up test directory
        test_dir = self.__class__.base_test_dir / self._testMethodName
        if test_dir.exists():
            shutil.rmtree(test_dir)
            logger.info(f"Cleaned up test directory: {test_dir}")

        logger.info("-" * 50)

    def test_initialize_dataset(self):
        """Test initializing a new dataset"""
        logger.info("Testing dataset initialization")

        # Create recorder instance without initializing dataset
        recorder = LeRobotDatasetRecorder(
            robot_name="test_robot",
            dataset_config=self.dataset_config,
            image_writer_threads=1,
            grounded_skill_path=self.grounded_skills_path,
            # Explicitly set to None to prevent auto-initialization
            resume_path=None,
        )

        # Verify dataset structure
        dataset_dir = Path(recorder.root)
        self.assertTrue(dataset_dir.exists(), "Dataset directory should exist")
        self.assertTrue((dataset_dir / "meta").exists(), "Meta directory should exist")
        meta_skills_dir = dataset_dir / "meta" / "skills"
        self.assertTrue(meta_skills_dir.exists(), "Skills directory should exist")
        logger.info("Dataset structure verified")

    def test_resume_dataset(self):
        """Test resuming from an existing dataset"""
        logger.info("Testing dataset resume functionality")

        # First create an initial dataset
        logger.info("Creating initial dataset...")
        initial_recorder = LeRobotDatasetRecorder(
            robot_name="test_robot",
            dataset_config=self.dataset_config,
            image_writer_threads=1,
            grounded_skill_path=self.grounded_skills_path,
        )
        initial_root = initial_recorder.root
        logger.info(f"Initial dataset root directory: {initial_root}")

        # Add a test frame and record an episode
        logger.info("Recording test episode...")
        initial_recorder.toggle_recording()  # Start recording

        # Create test frame for resume test
        test_frame_resume = {
            # Image features
            "observation_images_right_eye": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_left_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_right_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            # State features
            "observation_states_ee_pose_left": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_left": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_left": torch.zeros(
                1, dtype=torch.float32
            ),
            "observation_states_ee_pose_right": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_right": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_right": torch.zeros(
                1, dtype=torch.float32
            ),
            # Action features
            "action_left": torch.zeros(10, dtype=torch.float32),
            "action_right": torch.zeros(10, dtype=torch.float32),
            # Timestamp
            "timestamp": torch.tensor([0.0], dtype=torch.float32),
        }

        initial_recorder.add_frame(test_frame_resume)
        initial_recorder.toggle_recording()  # Stop recording
        initial_recorder.save_episode("success")  # Save with success status

        # Create a new recorder instance without initialization
        logger.info("Creating resumed dataset...")
        resumed_recorder = LeRobotDatasetRecorder.__new__(LeRobotDatasetRecorder)
        # Set all required attributes
        resumed_recorder.robot_name = "test_robot"
        resumed_recorder.dataset_config = self.dataset_config
        resumed_recorder.image_writer_threads = 1
        resumed_recorder.grounded_skill_path = self.grounded_skills_path
        resumed_recorder.video_encode_method = "ffmpeg"
        resumed_recorder.task_id = self.dataset_config["task_id"]
        resumed_recorder.skill_ids = self.dataset_config["skill_ids"]
        resumed_recorder.fps = self.dataset_config["fps"]
        resumed_recorder.use_videos = self.dataset_config["use_videos"]
        resumed_recorder.robot_type = self.dataset_config["robot_type"]
        resumed_recorder.features = self.dataset_config["features"]
        resumed_recorder.repo_id = self.dataset_config["repo_id"]
        resumed_recorder.episode_start = False
        resumed_recorder.terminate_episode = False
        resumed_recorder.episode_count = 0
        resumed_recorder.episode_saved = 0
        resumed_recorder.breakpoints_count = 0
        resumed_recorder.breakpoints_record = []
        resumed_recorder.skill_status = []
        resumed_recorder.use_audio = False
        resumed_recorder.audio_recorder = None
        resumed_recorder.send_instruction = False
        resumed_recorder.instruction = None

        # Initialize with resume path
        resumed_recorder._initialize_dataset(resume_path=initial_root)

        # Verify resumed dataset has correct configuration
        self.assertEqual(resumed_recorder.root, initial_root)
        # Should have 1 saved episode
        self.assertEqual(resumed_recorder.episode_saved, 1)
        # Should have 1 episode count
        self.assertEqual(resumed_recorder.episode_count, 1)

        # Verify dataset structure is preserved
        dataset_dir = Path(resumed_recorder.root)
        self.assertTrue(dataset_dir.exists(), "Dataset directory should exist")
        self.assertTrue((dataset_dir / "meta").exists(), "Meta directory should exist")
        meta_skills_dir = dataset_dir / "meta" / "skills"
        self.assertTrue(meta_skills_dir.exists(), "Skills directory should exist")
        logger.info("Resumed dataset structure verified")

    def test_save_episode(self):
        """Test episode saving functionality including abort behavior"""
        logger.info("Testing episode saving functionality")

        # Create recorder instance
        recorder = LeRobotDatasetRecorder(
            robot_name="test_robot",
            dataset_config=self.dataset_config,
            image_writer_threads=1,
            grounded_skill_path=self.grounded_skills_path,
        )

        # Test successful episode save
        logger.info("Testing successful episode save...")
        recorder.toggle_recording()  # Start recording

        # Create first test frame for successful save
        test_frame_success = {
            # Image features
            "observation_images_right_eye": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_left_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_right_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            # State features
            "observation_states_ee_pose_left": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_left": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_left": torch.zeros(
                1, dtype=torch.float32
            ),
            "observation_states_ee_pose_right": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_right": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_right": torch.zeros(
                1, dtype=torch.float32
            ),
            # Action features
            "action_left": torch.zeros(10, dtype=torch.float32),
            "action_right": torch.zeros(10, dtype=torch.float32),
            # Timestamp
            "timestamp": torch.tensor([0.0], dtype=torch.float32),
        }

        recorder.add_frame(test_frame_success)
        recorder.toggle_recording()  # Stop recording
        recorder.save_episode("success")  # Save with success status

        # Verify episode was saved
        self.assertEqual(recorder.episode_saved, 1)
        self.assertEqual(recorder.episode_count, 1)

        # Test episode abort
        logger.info("Testing episode abort...")
        recorder.toggle_recording()  # Start recording

        # Create second test frame for abort test
        test_frame_abort = {
            # Image features
            "observation_images_right_eye": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_left_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_right_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            # State features
            "observation_states_ee_pose_left": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_left": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_left": torch.zeros(
                1, dtype=torch.float32
            ),
            "observation_states_ee_pose_right": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_right": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_right": torch.zeros(
                1, dtype=torch.float32
            ),
            # Action features
            "action_left": torch.zeros(10, dtype=torch.float32),
            "action_right": torch.zeros(10, dtype=torch.float32),
            # Timestamp
            "timestamp": torch.tensor([0.0], dtype=torch.float32),
        }

        recorder.add_frame(test_frame_abort)
        recorder.toggle_recording()  # Stop recording
        recorder.save_episode("abort")  # Abort episode

        # Verify episode was not saved
        # Should still be 1 after abort
        self.assertEqual(recorder.episode_saved, 1)
        self.assertEqual(recorder.episode_count, 1)

        # Test another successful episode after abort
        logger.info("Testing successful episode after abort...")
        recorder.toggle_recording()  # Start recording

        # Create third test frame for final success test
        test_frame_final = {
            # Image features
            "observation_images_right_eye": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_left_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_right_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            # State features
            "observation_states_ee_pose_left": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_left": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_left": torch.zeros(
                1, dtype=torch.float32
            ),
            "observation_states_ee_pose_right": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_right": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_right": torch.zeros(
                1, dtype=torch.float32
            ),
            # Action features
            "action_left": torch.zeros(10, dtype=torch.float32),
            "action_right": torch.zeros(10, dtype=torch.float32),
            # Timestamp
            "timestamp": torch.tensor([0.0], dtype=torch.float32),
        }

        recorder.add_frame(test_frame_final)
        recorder.toggle_recording()  # Stop recording
        recorder.save_episode("success")  # Save with success status

        # Verify new episode was saved
        self.assertEqual(recorder.episode_saved, 2)
        self.assertEqual(recorder.episode_count, 2)

        logger.info("Episode saving tests completed")

    def test_add_breakpoint(self):
        """Test breakpoint addition functionality"""
        logger.info("Testing breakpoint addition functionality")

        # Create recorder instance
        recorder = LeRobotDatasetRecorder(
            robot_name="test_robot",
            dataset_config=self.dataset_config,
            image_writer_threads=1,
            grounded_skill_path=self.grounded_skills_path,
        )

        # Start recording
        recorder.toggle_recording()

        # Create first test frame
        test_frame1 = {
            # Image features
            "observation_images_right_eye": torch.ones(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_left_wrist": torch.ones(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_right_wrist": torch.ones(
                (480, 640, 3), dtype=torch.uint8
            ),
            # State features
            "observation_states_ee_pose_left": torch.ones(9, dtype=torch.float32),
            "observation_states_joint_angle_left": torch.ones(7, dtype=torch.float32),
            "observation_states_gripper_position_left": torch.ones(
                1, dtype=torch.float32
            ),
            "observation_states_ee_pose_right": torch.ones(9, dtype=torch.float32),
            "observation_states_joint_angle_right": torch.ones(7, dtype=torch.float32),
            "observation_states_gripper_position_right": torch.ones(
                1, dtype=torch.float32
            ),
            # Action features
            "action_left": torch.ones(10, dtype=torch.float32),
            "action_right": torch.ones(10, dtype=torch.float32),
            # Timestamp
            "timestamp": torch.tensor([0.0], dtype=torch.float32),
        }

        # Create second test frame with different values
        test_frame2 = {
            # Image features
            "observation_images_right_eye": torch.ones((480, 640, 3), dtype=torch.uint8)
            * 2,
            "observation_images_left_wrist": torch.ones(
                (480, 640, 3), dtype=torch.uint8
            )
            * 2,
            "observation_images_right_wrist": torch.ones(
                (480, 640, 3), dtype=torch.uint8
            )
            * 2,
            # State features
            "observation_states_ee_pose_left": torch.ones(9, dtype=torch.float32) * 2,
            "observation_states_joint_angle_left": torch.ones(7, dtype=torch.float32)
            * 2,
            "observation_states_gripper_position_left": torch.ones(
                1, dtype=torch.float32
            )
            * 2,
            "observation_states_ee_pose_right": torch.ones(9, dtype=torch.float32) * 2,
            "observation_states_joint_angle_right": torch.ones(7, dtype=torch.float32)
            * 2,
            "observation_states_gripper_position_right": torch.ones(
                1, dtype=torch.float32
            )
            * 2,
            # Action features
            "action_left": torch.ones(10, dtype=torch.float32) * 2,
            "action_right": torch.ones(10, dtype=torch.float32) * 2,
            # Timestamp
            "timestamp": torch.tensor([1.0], dtype=torch.float32),
        }

        # Add first frame and breakpoint
        recorder.add_frame(test_frame1)
        recorder.add_breakpoint()
        print(recorder.breakpoints_record)

        # Add second frame and breakpoint
        recorder.add_frame(test_frame2)
        recorder.add_breakpoint()
        # print(recorder.breakpoints_record)

        # Stop recording
        recorder.toggle_recording()

        # Save episode
        # recorder.save_episode("success")

        # Verify breakpoint was added correctly
        self.assertEqual(len(recorder.breakpoints_record), 2)
        self.assertEqual(recorder.breakpoints_record[0], 1)
        self.assertEqual(recorder.breakpoints_record[1], 2)
        self.assertEqual(len(recorder.skill_status), 2)
        self.assertEqual(recorder.skill_status[0], "success")
        self.assertEqual(recorder.skill_status[1], "success")

        # Verify skill index was updated
        self.assertIsInstance(recorder.current_skill, SkillNode)
        self.assertIsInstance(recorder.current_skill.meta, SkillMetadata)
        self.assertEqual(
            recorder.current_skill.meta.skill_id,  # type: ignore
            "xarm_mobile_dual.place_bowl_on_plate_e5159b2f",
        )

        # toggle many times and check skill looping works
        for _ in range(5):
            recorder.add_breakpoint()

        self.assertEqual(
            recorder.current_skill.meta.skill_id,  # type: ignore
            "xarm_mobile_dual.place_bowl_on_plate_e5159b2f",
        )
        recorder.save_episode("abort")
        logger.info("Breakpoint addition tests completed")

    def test_cleanup(self):
        """Test cleanup functionality"""
        logger.info("Testing cleanup functionality")

        # Create recorder instance
        recorder = LeRobotDatasetRecorder(
            robot_name="test_robot",
            dataset_config=self.dataset_config,
            image_writer_threads=1,
            grounded_skill_path=self.grounded_skills_path,
        )

        # Record and save first episode
        recorder.toggle_recording()
        test_frame = {
            # Image features
            "observation_images_right_eye": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_left_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_right_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            # State features
            "observation_states_ee_pose_left": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_left": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_left": torch.zeros(
                1, dtype=torch.float32
            ),
            "observation_states_ee_pose_right": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_right": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_right": torch.zeros(
                1, dtype=torch.float32
            ),
            # Action features
            "action_left": torch.zeros(10, dtype=torch.float32),
            "action_right": torch.zeros(10, dtype=torch.float32),
            # Timestamp
            "timestamp": torch.tensor([0.0], dtype=torch.float32),
        }
        recorder.add_frame(test_frame)
        recorder.toggle_recording()
        recorder.save_episode("success")

        # Start recording another episode but don't save it
        recorder.toggle_recording()
        test_frame2 = {
            # Image features
            "observation_images_right_eye": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_left_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            "observation_images_right_wrist": torch.zeros(
                (480, 640, 3), dtype=torch.uint8
            ),
            # State features
            "observation_states_ee_pose_left": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_left": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_left": torch.zeros(
                1, dtype=torch.float32
            ),
            "observation_states_ee_pose_right": torch.zeros(9, dtype=torch.float32),
            "observation_states_joint_angle_right": torch.zeros(7, dtype=torch.float32),
            "observation_states_gripper_position_right": torch.zeros(
                1, dtype=torch.float32
            ),
            # Action features
            "action_left": torch.zeros(10, dtype=torch.float32),
            "action_right": torch.zeros(10, dtype=torch.float32),
            # Timestamp
            "timestamp": torch.tensor([0.0], dtype=torch.float32),
        }
        recorder.add_frame(test_frame2)
        recorder.toggle_recording()

        # Store the current episode count
        initial_episode_count = recorder.episode_count
        initial_episode_saved = recorder.episode_saved

        # Call cleanup
        recorder.cleanup()

        # Verify cleanup behavior
        self.assertEqual(
            recorder.episode_saved,
            initial_episode_saved + 1,
            "Cleanup should save pending episode",
        )
        self.assertEqual(
            recorder.episode_count,
            initial_episode_count,
            "Episode count should remain unchanged",
        )

        logger.info("Cleanup tests completed")


if __name__ == "__main__":
    unittest.main()
