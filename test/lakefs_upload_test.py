"""
Test script for LakeFS integration with LeRobotDatasetManager.
Tests whether the dataset manager can create a branch in the real LakeFS repository.
"""

import os
import tempfile
import shutil
from pathlib import Path
import logging
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_lakefs_branch_creation_real():
    """
    Test that LeRobotDatasetManager can create a branch in the real LakeFS repository.
    """
    # Set up environment variables from rclone.conf
    os.environ["LAKEFS_ACCESS_KEY_ID"] = "AKIAJHQUK2SQ6CSZ5HJQ"
    os.environ["LAKEFS_SECRET_ACCESS_KEY"] = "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"
    os.environ["LAKEFS_ENDPOINT_URL"] = "http://lakefs.tail44e147.ts.net:8000"
    
    # Create a unique temporary directory for this test
    temp_dir = tempfile.mkdtemp(prefix="lakefs_real_test_")
    temp_path = Path(temp_dir)
    
    try:
        # Import LakeFS client
        import lakefs
        from lakefs.client import Client
        
        # Test parameters
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        repo_id = f"test_dataset_{timestamp}"
        fps = 30
        robot_type = "test_robot"
        
        logger.info(f"Testing LakeFS branch creation with repo_id: {repo_id}")
        logger.info(f"Using temporary directory: {temp_path}")
        logger.info(f"Target repository: lakefs://us-dataset/")
        
        
        # Import LeRobotDatasetManager
        from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager
        
        # Create a simple feature configuration
        features = {
            "observation_image": {
                "dtype": "image",
                "shape": [3, 224, 224]
            },
            "action": {
                "dtype": "float32",
                "shape": [7]
            },
            "timestamp": {
                "dtype": "float32",
                "shape": [1]
            },
            "episode_index": {
                "dtype": "int64",
                "shape": [1]
            },
            "frame_index": {
                "dtype": "int64",
                "shape": [1]
            },
            "task_index": {
                "dtype": "int64",
                "shape": [1]
            },
            "env_index": {
                "dtype": "int64",
                "shape": [1]
            },
            "index": {
                "dtype": "int64",
                "shape": [1]
            }
        }
        
        logger.info("Creating LeRobotDatasetManager with live_upload=True...")
        
        # Create the dataset manager with live_upload=True
        dataset_manager = LeRobotDatasetManager.create(
            repo_id=repo_id,
            fps=fps,
            root=temp_path,
            robot_type=robot_type,
            features=features,
            use_videos=False,  # Disable videos for faster testing
            live_upload=True,  # Enable LakeFS integration
            tolerance_s=1e-4,
            image_writer_processes=0,
            image_writer_threads=0
        )
        
        logger.info("✅ LeRobotDatasetManager created successfully!")
        
        # Check if the branch was created in LakeFS
        try:
            # Get the repository
            client = Client(
            username=os.getenv("LAKEFS_ACCESS_KEY_ID"),
            password=os.getenv("LAKEFS_SECRET_ACCESS_KEY"),
            host=os.getenv("LAKEFS_ENDPOINT_URL"),
        )
            repo = lakefs.repository("us-dataset",client=client)
            
            # List branches to see if our branch exists
            branches = repo.branches()
            branch_names = [branch.id for branch in branches]
            
            logger.info(f"Available branches in us-dataset: {branch_names}")
            
            if repo_id in branch_names:
                logger.info(f"✅ Branch '{repo_id}' successfully created in LakeFS!")
                
                # Get branch details
                branch = repo.branch(repo_id)
                logger.info(f"✅ Branch details:")
                logger.info(f"   - Branch ID: {branch.id}")
                logger.info(f"   - Source: {getattr(branch, 'source', 'N/A')}")
                
                # Clean up: delete the test branch
                try:
                    branch.delete()
                    logger.info(f"✅ Test branch '{repo_id}' deleted successfully")
                except Exception as e:
                    logger.warning(f"⚠️  Could not delete test branch: {e}")
                
                return True
            else:
                logger.error(f"❌ Branch '{repo_id}' was not found in LakeFS!")
                logger.error(f"Available branches: {branch_names}")
                return False
                
        except Exception as e:
            logger.error(f"❌ Failed to check branch existence: {e}")
            return False
        
    except Exception as e:
        logger.error(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # Clean up temporary directory
        if temp_path.exists():
            shutil.rmtree(temp_path)
        logger.info("🧹 Cleaned up temporary directory")



def test_upload_episode_real():
    """
    Test that LeRobotDatasetManager can upload an episode from an existing dataset to LakeFS.
    """
    # Set up environment variables from rclone.conf
    os.environ["LAKEFS_ACCESS_KEY_ID"] = "AKIAJHQUK2SQ6CSZ5HJQ"
    os.environ["LAKEFS_SECRET_ACCESS_KEY"] = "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"
    os.environ["LAKEFS_ENDPOINT_URL"] = "http://lakefs.tail44e147.ts.net:8000"
    
    # Path to the existing dataset
    dataset_path = Path("/home/zhexin/test_data/packing_stage2_250811")
    
    try:
        # Import LakeFS client
        import lakefs
        from lakefs.client import Client
        
        # Test parameters
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        repo_id = f"test_upload_{timestamp}"
        
        logger.info(f"Testing episode upload with repo_id: {repo_id}")
        logger.info(f"Using existing dataset: {dataset_path}")
        logger.info(f"Target repository: lakefs://us-dataset/")
        
        # Import LeRobotDatasetManager
        from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager
        
        logger.info("Loading existing dataset with live_upload=True...")
        
        # Load the existing dataset with live upload enabled
        dataset_manager = LeRobotDatasetManager(
            repo_id=repo_id,
            root=dataset_path,
            local_files_only=True,
            live_upload=True,  # Enable LakeFS integration
            tolerance_s=1e-4,
            debug_sampling=True
        )
        
        logger.info("✅ Dataset loaded successfully!")
        logger.info(f"Dataset info:")
        logger.info(f"   - Robot type: {dataset_manager.meta.robot_type}")
        logger.info(f"   - Total episodes: {dataset_manager.meta.total_episodes}")
        logger.info(f"   - Total frames: {dataset_manager.meta.total_frames}")
        logger.info(f"   - Tasks: {list(dataset_manager.meta.tasks.values())}")
        
        # Check if the branch was created in LakeFS
        try:
            # Get the repository
            client = Client(
                username=os.getenv("LAKEFS_ACCESS_KEY_ID"),
                password=os.getenv("LAKEFS_SECRET_ACCESS_KEY"),
                host=os.getenv("LAKEFS_ENDPOINT_URL"),
            )
            repo = lakefs.repository("us-dataset", client=client)
            
            # List branches to see if our branch exists
            branches = repo.branches()
            branch_names = [branch.id for branch in branches]
            
            logger.info(f"Available branches in us-dataset: {branch_names}")
            
            if repo_id in branch_names:
                logger.info(f"✅ Branch '{repo_id}' successfully created in LakeFS!")
                
                # Test uploading episode 0
                logger.info("Testing _upload_episode(0)...")
                
                try:
                    # Call the upload episode method
                    dataset_manager._upload_episode(0)
                    logger.info("✅ Episode 0 upload completed!")
                    
                    # Check if files were uploaded to LakeFS
                    # Expected path: robot_name/robot_task/dataset_root/episode_000000*
                    robot_name = dataset_manager.meta.robot_type or "unknown_robot"
                    first_task = list(dataset_manager.meta.tasks.values())[0]
                    robot_task = first_task.replace(" ", "_").replace("/", "_")
                    dataset_root = dataset_manager.root.name
                    expected_path_prefix = f"{robot_name}/{robot_task}/{dataset_root}/"
                    
                    logger.info(f"Checking for uploaded files with prefix: {expected_path_prefix}")
                    
                    # List objects in the branch to see what was uploaded
                    try:
                        # Get the branch
                        branch = repo.branch(repo_id)
                        
                        # List objects with the expected prefix
                        objects = branch.objects()
                        uploaded_files = []
                        
                        for obj in objects:
                            if obj.path.startswith(expected_path_prefix):
                                uploaded_files.append(obj.path)
                        
                        logger.info(f"Found {len(uploaded_files)} uploaded files:")
                        for file_path in uploaded_files[:10]:  # Show first 10 files
                            logger.info(f"   - {file_path}")
                        if len(uploaded_files) > 10:
                            logger.info(f"   ... and {len(uploaded_files) - 10} more files")
                        
                        if uploaded_files:
                            logger.info("✅ Files successfully uploaded to LakeFS!")
                            
                            # Check for specific episode files
                            episode_files = [f for f in uploaded_files if "episode_000000" in f]
                            meta_files = [f for f in uploaded_files if "meta/" in f]
                            
                            logger.info(f"Episode 0 specific files: {len(episode_files)}")
                            logger.info(f"Meta files: {len(meta_files)}")
                            
                            if episode_files or meta_files:
                                logger.info("✅ Episode upload test PASSED!")
                                return True
                            else:
                                logger.error("❌ No episode-specific files found in upload!")
                                return False
                        else:
                            logger.error("❌ No files found in LakeFS with expected prefix!")
                            return False
                            
                    except Exception as e:
                        logger.error(f"❌ Failed to list uploaded objects: {e}")
                        return False
                    
                except Exception as e:
                    logger.error(f"❌ Failed to upload episode 0: {e}")
                    import traceback
                    traceback.print_exc()
                    return False
                
            else:
                logger.error(f"❌ Branch '{repo_id}' was not found in LakeFS!")
                logger.error(f"Available branches: {branch_names}")
                return False
                
        except Exception as e:
            logger.error(f"❌ Failed to check LakeFS: {e}")
            import traceback
            traceback.print_exc()
            return False
        
    except Exception as e:
        logger.error(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # Clean up: delete the test branch
        try:
            client = Client(
                username=os.getenv("LAKEFS_ACCESS_KEY_ID"),
                password=os.getenv("LAKEFS_SECRET_ACCESS_KEY"),
                host=os.getenv("LAKEFS_ENDPOINT_URL"),
            )
            repo = lakefs.repository("us-dataset", client=client)
            if repo_id in [branch.id for branch in repo.branches()]:
                branch = repo.branch(repo_id)
                branch.delete()
                logger.info(f"✅ Test branch '{repo_id}' deleted successfully")
        except Exception as e:
            logger.warning(f"⚠️  Could not delete test branch: {e}")


if __name__ == "__main__":
    # # Run both tests
    # logger.info("=" * 60)
    # logger.info("Running LakeFS integration tests...")
    # logger.info("=" * 60)
    
    # # Test 1: Branch creation
    # logger.info("\n🧪 Test 1: Branch Creation")
    # logger.info("-" * 30)
    # success1 = test_lakefs_branch_creation_real()
    
    # Test 2: Episode upload
    logger.info("\n🧪 Test 2: Episode Upload")
    logger.info("-" * 30)
    success2 = test_upload_episode_real()
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Test Summary:")
    logger.info(f"  Branch Creation: {'✅ PASSED' if success1 else '❌ FAILED'}")
    logger.info(f"  Episode Upload:  {'✅ PASSED' if success2 else '❌ FAILED'}")
    logger.info("=" * 60)
    
    exit(0 if (success1 and success2) else 1)
