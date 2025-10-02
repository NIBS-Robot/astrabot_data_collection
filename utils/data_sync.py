import os
import subprocess
import threading
from typing import Optional, Tuple
import logging
import shutil

logger = logging.getLogger(__name__)

REQUIRED_ENV_VARS = ["RCLONE_S3_PROVIDER", "RCLONE_S3_ENV_AUTH", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "RCLONE_S3_ENDPOINT"]

def check_environment_variables():
    """Check if all required environment variables are set."""
    env = os.environ.copy()
    missing_env_vars = [env_var for env_var in REQUIRED_ENV_VARS if not env.get(env_var)]
    if missing_env_vars:
        logger.error(f"❌ Missing environment variables: {missing_env_vars}")
        raise RuntimeError(f"Missing environment variables: {missing_env_vars}")

    return env


def perform_sync_cycle( 
    output_dir: str, 
    shared_output_dir: str,
    local_output_dir: str,
    sync_count: Optional[int] = None
) -> bool:
    """
    Perform one complete sync cycle (rclone to cloud + rsync to local).
    
    Args:
        output_dir: Local output directory to sync
        shared_output_dir: Remote storage directory to sync to
        local_output_dir: Local directory to sync to
        sync_count: Optional sync count for logging
        
    Returns:
        bool: True if sync was successful, False otherwise
    """
    sync_label = f"Sync #{sync_count}" if sync_count is not None else "Sync"
    
    # Check if output directory exists
    if not os.path.exists(output_dir):
        logger.warning(f"Output directory {output_dir} does not exist")
        return False
    
    success = True
    
    # Sync to cloud using rclone
    try:
        result = rclone_copy_to_cloud(shared_output_dir, output_dir)
        
        # Parse rclone output to show transfer information
        if "Transferred:" in result.stdout:
            # Extract transfer info from rclone output
            lines = result.stdout.split("\n")
            for line in lines:
                if "Transferred:" in line:
                    logger.info(f"📁 {sync_label}: {line.strip()}")
                    break
        else:
            logger.info(f"📁 {sync_label}: No new files to transfer to cloud")
            
    except RuntimeError as e:
        logger.error(f"⚠️  {sync_label}: Error syncing to cloud: {e}")
        success = False
    except Exception as e:
        logger.error(f"⚠️  {sync_label}: Unexpected error syncing to cloud: {e}")
        success = False
    
    # Sync to local using rsync
    try:
        subprocess.run(
            [
                "rsync",
                "-av",
                f"{output_dir}/",
                f"{local_output_dir}/",
            ],
            check=True,
        )
        logger.info(f"📁 {sync_label}: Successfully synced to local")
        
    except subprocess.CalledProcessError as e:
        logger.error(f"⚠️  {sync_label}: Error syncing to local: {e}")
        if hasattr(e, 'stderr') and e.stderr:
            logger.error(f"   Error details: {e.stderr}")
        success = False
    
    return success


def start_continuous_sync(
    bucket_name: str, local_root: str, output_dir: str, submission_id: str, sync_interval: int = 60
):
    """Start continuous syncing of output directory to remote storage in a background thread."""
    ray_output_dir = f"{local_root}/ray_outputs/{submission_id}"
    os.makedirs(ray_output_dir, exist_ok=True)

    shared_output_dir = f":s3:{bucket_name}/ray_outputs/{submission_id}"
    local_output_dir = f"{local_root}/ray_outputs/{submission_id}"

    logger.info(f"🔄 Starting continuous sync: {output_dir} -> {shared_output_dir}")
    logger.info(f"   Local output directory: {local_output_dir}")
    logger.info(f"   Sync interval: {sync_interval} seconds")

    # Create a shutdown event to stop the sync worker
    shutdown_event = threading.Event()

    def sync_worker():
        """Background worker that continuously syncs the output directory to remote storage."""
        sync_count = 0
        while not shutdown_event.is_set():
            sync_count += 1
            perform_sync_cycle(output_dir, shared_output_dir, local_output_dir, sync_count)

            # Wait for the sync interval or a shutdown signal
            if shutdown_event.wait(timeout=sync_interval):
                break

    # Start the sync worker in a daemon thread
    sync_thread = threading.Thread(target=sync_worker, daemon=True)
    sync_thread.start()

    return sync_thread, shared_output_dir, shutdown_event


def perform_final_sync(
    bucket_name: str,
    local_root: str,
    output_dir: str, 
    submission_id: str,
    wait_for_sync_thread: Optional[Tuple[threading.Thread, threading.Event]] = None,
    wait_timeout: int = 30
) -> bool:
    """
    Perform a final sync cycle and optionally wait for background sync thread to finish.
    """
    logger.info(f"🔄 Performing final sync for {submission_id}...")
    shared_output_dir = f":s3:{bucket_name}/ray_outputs/{submission_id}"
    local_output_dir = f"{local_root}/ray_outputs/{submission_id}"
    
    # Wait for background sync thread if provided
    if wait_for_sync_thread:
        sync_thread, shutdown_event = wait_for_sync_thread
        
        if sync_thread.is_alive():
            logger.info(f"⏳ Shutting down background sync thread...")
            shutdown_event.set()
            logger.info(f"⏳ Waiting for background sync thread to finish (timeout: {wait_timeout}s)...")
            sync_thread.join(timeout=wait_timeout)
            
            if sync_thread.is_alive():
                logger.warning(f"⚠️  Background sync thread did not finish within {wait_timeout}s")
            else:
                logger.info("✅ Background sync thread finished")
        
        # Perform one final sync cycle
    success = perform_sync_cycle(output_dir, shared_output_dir, local_output_dir, "Final")
    
    if success:
        logger.info("✅ Final sync completed successfully")
    else:
        logger.error("❌ Final sync had errors")
    
    return success

def sync_from_cloud(dataset_root: str, bucket_name: str, data: Optional[list[str]] = None) -> None:
    """Sync code and data from remote storage to local SSD."""

    if not data:
        logging.info("Skipping data sync (no --data specified)")
        return

    # Sync code from object storage to local code directory

    logger.info(f"📋 Data to sync: {data}")
    logger.info(f"📁 Data bucket: {bucket_name}")
    # Sync each specified data path
    for data_path in data:
        source_data = ":s3:" + os.path.join(bucket_name, data_path)
        local_data = os.path.join(dataset_root, data_path)
        rclone_sync_to_local(source_data, local_data)


def rclone_copy_to_cloud(dest_data: str, local_data: str):
    """Copy a data path from local directory to remote storage."""
    env = check_environment_variables()

    logger.info(f"Copying from local directory to remote storage: {local_data} -> {dest_data}")
    try:
        result = subprocess.run(
            ["rclone", "copy", "--progress", local_data, dest_data],
            check=True,
            capture_output=True,
            text=True,
            env=env
        )
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Error: {e}")
        raise RuntimeError(f"Data copy failed: {e}")

def rclone_sync_to_local(source_data: str, local_data: str):
    """Sync a data path from remote storage to local directory."""

    env = check_environment_variables()

    logger.info(
        f"Syncing from remote source to local directory: {source_data} -> {local_data}"
    )
    # Ensure the local data directory exists
    os.makedirs(local_data, exist_ok=True)

    # Check if the source directory exists and contains files before syncing
    try:
        result = subprocess.run(
            ["rclone", "ls", source_data],
            capture_output=True,
            text=True,
            check=True,
            env=env
        )
        items = result.stdout.splitlines()
        if not items:
            logger.error(
                f"❌ Error: Source directory '{source_data}' does not contain accessible files"
            )
            raise RuntimeError(
                f"Data sync failed: {local_data} is empty or inaccessible"
            )
        logger.info(f"✅ Source directory exists and contains {len(items)} items")
    except subprocess.CalledProcessError as e:
        logger.error(
            f"❌ Error: Source directory '{source_data}' does not exist or is not accessible"
        )
        raise RuntimeError(f"rclone error: {e.stderr}")

    # Proceed with sync
    logger.info(f"Starting sync for {local_data}...")
    try:
        result = subprocess.run(
            ["rclone", "sync", source_data, local_data],
            capture_output=True,
            text=True,
            check=True,
            env=env
        )
        logger.info(f"✅ Successfully synced {local_data}")

        # Verify the sync worked by checking if local directory has files
        if os.path.exists(local_data):
            local_files = os.listdir(local_data)
            logger.info(
                f"✅ Local directory '{local_data}' contains {len(local_files)} items"
            )
        else:
            logger.warning(f"⚠️  Warning: Local directory '{local_data}' was not created")

    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Error syncing {local_data}: {e}")
        logger.error(f"rclone stdout: {e.stdout}")
        logger.error(f"rclone stderr: {e.stderr}")
        raise RuntimeError(f"Data sync failed for {local_data}: {e}")

class DataSyncManager:
    """
    Simple utility class for data synchronization operations.
    Sync data to local directory and sync outputs to remote and local.
    A deterministic temporary directory is created with the predefined path: {nfs_root}/dataset_{submission_id}.

    Usage:
        manager = DataSyncManager(bucket_name=..., local_root=..., output_dir=..., submission_id=...)
        manager.sync_data(data=[...])  # Sync data from remote to local
        manager.sync_outputs()  # Sync outputs to remote and local
    """

    def __init__(
        self,
        bucket_name: str,
        local_root: str,
        nfs_root: str,
        output_dir: str,
        submission_id: str,
        manual_sync: bool = True,
    ) -> None:
        """
        Args:
            bucket_name (str): S3 bucket name
            local_root (str): Local root directory
            nfs_root (str): NFS root directory
            output_dir (str): Directory path where outputs are stored
            submission_id (str): Submission ID
        """
        self.bucket_name = bucket_name
        self.local_root = local_root
        self.nfs_root = nfs_root
        self.output_dir = output_dir
        self.submission_id = submission_id
            
        # Sync data to pre
        self.tmp_dir = os.path.join(self.nfs_root, f"dataset_{self.submission_id}")
        self._shared_output_dir = f":s3:{self.bucket_name}/ray_outputs/{self.submission_id}"
        self._local_output_dir = f"{self.local_root}/ray_outputs/{self.submission_id}"
            

    def sync_data(self, data: Optional[list[str]] = None) -> None:
        """Sync datasets/code from remote storage down to local directory.

        A deterministic temporary directory is created with the predefined path: {nfs_root}/dataset_{submission_id}.
        Args:
            data (Optional[list[str]]): Data paths to sync from remote
        """
        check_environment_variables()
        os.makedirs(self.tmp_dir, exist_ok=True)

        if not data:
            logger.info("No data specified for syncing")
            return
            
        
        sync_from_cloud(dataset_root=self.tmp_dir, bucket_name=self.bucket_name, data=data)
        logger.info(f"Synced data to: {self.tmp_dir}")


    def sync_outputs(self) -> bool:
        """Perform one immediate sync cycle of job outputs to remote and local mirrors."""
        return perform_sync_cycle(
            output_dir=self.output_dir,
            shared_output_dir=self._shared_output_dir,
            local_output_dir=self._local_output_dir,
        )


    def cleanup(self) -> None:
        """Cleanup the data sync manager.""" 
        perform_sync_cycle(self.output_dir, self._shared_output_dir, self._local_output_dir)

        if self.tmp_dir and os.path.exists(self.tmp_dir):
            logger.info(f"Cleaning up temp directory: {self.tmp_dir}")
            try:
                shutil.rmtree(self.tmp_dir)
                logger.info(f"✅ Cleaned up temp directory: {self.tmp_dir}")
            except Exception as e:
                logger.warning(f"⚠️  Failed to clean up temp directory {self.tmp_dir}: {e}")
