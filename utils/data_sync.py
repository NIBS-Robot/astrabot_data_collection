from policy_learning.training.train_configs import DataSyncConfig
import os
import subprocess
import threading
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def perform_sync_cycle( 
    output_dir: str, 
    shared_output_dir: str,
    local_output_dir: str,
    sync_count: Optional[int] = None
) -> bool:
    """
    Perform one complete sync cycle (rclone to cloud + rsync to local).
    
    Args:
        config: DataSyncConfig object
        output_dir: Local output directory to sync
        submission_id: Job submission ID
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
    config: DataSyncConfig, output_dir: str, submission_id: str, sync_interval: int = 60
):
    """Start continuous syncing of output directory to DigitalOcean object storage in a background thread."""
    ray_output_dir = f"{config.local_dir}/ray_outputs/{submission_id}"
    os.makedirs(ray_output_dir, exist_ok=True)

    shared_output_dir = f"{config.obj_storage_ssh}:{config.obj_storage_data}/ray_outputs/{submission_id}"
    local_output_dir = f"{config.local_dir}/ray_outputs/{submission_id}"

    logger.info(f"🔄 Starting continuous sync: {output_dir} -> {shared_output_dir}")
    logger.info(f"   Local output directory: {local_output_dir}")
    logger.info(f"   Sync interval: {sync_interval} seconds")

    # Create a shutdown event to stop the sync worker
    shutdown_event = threading.Event()

    def sync_worker():
        """Background worker that continuously syncs the output directory to DigitalOcean."""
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
    config: DataSyncConfig, 
    output_dir: str, 
    submission_id: str,
    wait_for_sync_thread: Optional[Tuple[threading.Thread, threading.Event]] = None,
    wait_timeout: int = 30
) -> bool:
    """
    Perform a final sync cycle and optionally wait for background sync thread to finish.
    """
    logger.info(f"🔄 Performing final sync for {submission_id}...")
    shared_output_dir = f"{config.obj_storage_ssh}:{config.obj_storage_data}/ray_outputs/{submission_id}"
    local_output_dir = f"{config.local_dir}/ray_outputs/{submission_id}"
    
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

def sync_from_cloud(config: DataSyncConfig, data: Optional[list[str]] = None) -> bool:
    """Sync code and data from DigitalOcean to local SSD."""
    # Create directories if they don't exist
    os.makedirs(config.local_dir, exist_ok=True)

    # Check if the local directory is writable
    if not os.access(config.local_dir, os.W_OK):
        raise RuntimeError(f"Local directory '{config.local_dir}' is not writable")

    logger.info(f"✅ Local data directory '{config.local_dir}' is ready for syncing")

    # Sync code from object storage to local code directory
    if data:
        logger.info(f"📋 Data to sync: {data}")
        logger.info(f"🔗 Object storage: {config.obj_storage_ssh}")
        logger.info(f"📁 Data path: {config.obj_storage_data}")
        # Sync each specified data path
        for data_path in data:
            source_data = (
                config.obj_storage_ssh
                + ":"
                + os.path.join(config.obj_storage_data, data_path)
            )
            local_data = os.path.join(config.local_dir, data_path)
            rclone_sync_to_local(source_data, local_data)
    else:
        logger.info("Skipping data sync (no --data specified)")

    return True

def rclone_copy_to_cloud(dest_data: str, local_data: str):
    """Copy a data path from local SSD to DigitalOcean."""
    logger.info(f"Copying from local SSD to DigitalOcean: {local_data} -> {dest_data}")
    try:
        result = subprocess.run(
            ["rclone", "copy", "--progress", local_data, dest_data],
            check=True,
            capture_output=True,
            text=True
        )
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Error: {e}")
        raise RuntimeError(f"Data copy failed: {e}")

def rclone_sync_to_local(source_data: str, local_data: str):
    """Sync a data path from DigitalOcean to local SSD."""
    logger.info(
        f"Syncing from DigitalOcean to local SSD: {source_data} -> {local_data}"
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
        logger.error(f"rclone error: {e.stderr}")
        raise RuntimeError(f"Data sync failed: {local_data} does not exist")

    # Proceed with sync
    logger.info(f"Starting sync for {local_data}...")
    try:
        result = subprocess.run(
            ["rclone", "sync", source_data, local_data],
            capture_output=True,
            text=True,
            check=True,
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