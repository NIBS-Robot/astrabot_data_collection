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



if __name__ == "__main__":
    success = test_lakefs_branch_creation_real()
    exit(0 if success else 1)
