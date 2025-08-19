from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, asdict, field
from enum import Enum
from datetime import datetime
import logging
from pymongo import MongoClient
from policy_learning.training.train_configs import MongoConfig
from policy_learning.training.train_configs import TrainPipelineConfig

logger = logging.getLogger(__name__)


def get_formatted_timestamp() -> str:
    """Get current timestamp in this format: YYYY-MM-DD HH:MM:SS"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def validate_timestamp_format(timestamp: str) -> bool:
    """Validate that a timestamp follows the required format."""
    try:
        datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
        return True
    except ValueError:
        return False


def timestamp_field() -> str:
    """Factory function for timestamp fields that enforces the format."""
    return field(default_factory=get_formatted_timestamp, metadata={"format": "%Y-%m-%d %H:%M:%S"})

class JobStatus(Enum):
    """Enum for job status."""
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass
class JobDocument:
    """Schema for job-related documents."""
    submission_id: str
    status: JobStatus
    description: str
    username: str
    email: str
    error: Optional[str] = None
    
    # Job configuration
    script_file: Optional[str] = None
    node_ip: Optional[str] = None
    num_gpus: Optional[Union[int, str]] = None
    num_cpus: Optional[Union[int, str]] = None
    num_workers: Optional[int] = None
    num_gpus_per_worker: Optional[int] = None
    num_cpus_per_worker: Optional[int] = None
    synced_files: Optional[List[str]] = None
    accelerator_type: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    
    created_at: str = timestamp_field()
    updated_at: str = timestamp_field()
    
    def __post_init__(self):
        """Validate timestamp formats after initialization."""
        if not validate_timestamp_format(self.created_at):
            raise ValueError(f"Invalid created_at format: {self.created_at}. Expected: YYYY-MM-DD HH:MM:SS")
        if not validate_timestamp_format(self.updated_at):
            raise ValueError(f"Invalid updated_at format: {self.updated_at}. Expected: YYYY-MM-DD HH:MM:SS")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert dataclass to dictionary."""
        data = asdict(self)
        # Convert JobStatus enum to string for MongoDB compatibility
        if 'status' in data and isinstance(data['status'], JobStatus):
            data['status'] = data['status'].value
        return data

    @classmethod
    def from_config(cls, cfg, script_path: Optional[str] = None) -> "JobDocument":
        """
        Create a JobDocument from a configuration object.
        
        Args:
            cfg: Configuration object (e.g., TrainPipelineConfig)
            script_path: Path to the script file
            
        Returns:
            JobDocument: A new job document
        """
        # Get script contents if path provided
        script_file = None
        if script_path:
            script_file = get_script_contents(script_path)
        
        # Extract job-related fields from config
        ray_job = getattr(cfg, 'ray_job', None)

        assert ray_job.submission_id is not None, "submission_id is required"
        assert ray_job.description is not None, "description is required"

        
        return cls(
            username=ray_job.username,
            email=ray_job.email,
            submission_id=ray_job.submission_id,
            status=JobStatus.RUNNING,
            description=ray_job.description,
            script_file=script_file,
            num_gpus=getattr(ray_job, 'num_gpus', None) if ray_job else None,
            num_cpus=getattr(ray_job, 'num_cpus', None) if ray_job else None,
            num_workers=getattr(ray_job, 'num_workers', None) if ray_job else None,
            num_gpus_per_worker=getattr(ray_job, 'num_gpus_per_worker', None) if ray_job else None,
            num_cpus_per_worker=getattr(ray_job, 'num_cpus_per_worker', None) if ray_job else None,
            accelerator_type=getattr(ray_job, 'accelerator_type', None) if ray_job else None,
            synced_files=getattr(ray_job, 'synced_files', None) if ray_job else None,
            config=cfg.to_dict() if hasattr(cfg, 'to_dict') else None
        )


def get_script_contents(script_path: str) -> Optional[str]:
    """
    Get the contents of a script file.
    
    Args:
        script_path: Path to the script file
        
    Returns:
        str: Contents of the script file, or None if error
    """
    try:
        with open(script_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.warning(f"Script file not found: {script_path}")
        return None
    except PermissionError:
        logger.warning(f"Permission denied reading: {script_path}")
        return None
    except Exception as e:
        logger.error(f"Error reading script {script_path}: {e}")
        return None

class RayJobsMongoClient:
    def __init__(self, config: MongoConfig):
        self.client = MongoClient(f"mongodb://{config.host}:{config.port}/")
        self.db = self.client[config.db]
        self.collection = self.db[config.collection]
    
    def insert_job(self, cfg: TrainPipelineConfig, script_path: str):
        job = JobDocument.from_config(cfg, script_path=script_path)
        print(f"✅ Job document created: {job.to_dict()}")
        self.collection.insert_one(job.to_dict())
        

    def update_job_status(self, submission_id: str, status: JobStatus, error: Optional[str] = None):
        self.collection.update_one(
            {"submission_id": submission_id},
            {"$set": {"status": status.value, "error": error, "updated_at": get_formatted_timestamp()}}
        )