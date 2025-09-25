"""Extended job manager for repo-level inspections."""

import asyncio
from typing import Dict, Optional, List, Any
from datetime import datetime
from enum import Enum
import threading
import logging

from ..inspection.job_manager import JobStatus, JobManager

logger = logging.getLogger(__name__)


class RepoJobStatus(Enum):
    IDLE = "idle"
    DISCOVERING_DATASETS = "discovering_datasets"
    PROCESSING_DATASETS = "processing_datasets"
    AGGREGATING_RESULTS = "aggregating_results"
    COMPLETED = "completed"
    FAILED = "failed"


class DatasetJobInfo:
    """Information about a single dataset job within a repo job."""

    def __init__(self, dataset_path: str, inspection_type: str):
        self.dataset_path = dataset_path
        self.inspection_type = inspection_type
        self.status = JobStatus.IDLE
        self.progress = 0.0
        self.result: Optional[Any] = None
        self.error: Optional[str] = None


class RepoJobInfo:
    """Information about a repo-level inspection job that coordinates multiple dataset jobs."""

    def __init__(self, repo: str, branch: str, inspection_type: str):
        self.repo = repo
        self.branch = branch
        self.inspection_type = inspection_type
        self.status = RepoJobStatus.IDLE
        self.progress = 0.0
        self.message = ""
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.error: Optional[str] = None
        self.result: Optional[Any] = None

        # Track individual dataset jobs
        self.dataset_jobs: Dict[str, DatasetJobInfo] = {}
        self.total_datasets = 0
        self.completed_datasets = 0
        self.failed_datasets = 0

    @property
    def job_key(self) -> str:
        return f"{self.repo}:{self.branch}:{self.inspection_type}"

    @property
    def elapsed_seconds(self) -> float:
        if self.started_at:
            end_time = self.completed_at or datetime.utcnow()
            return (end_time - self.started_at).total_seconds()
        return 0.0

    def add_dataset_job(self, dataset_path: str):
        """Add a dataset job to track."""
        self.dataset_jobs[dataset_path] = DatasetJobInfo(
            dataset_path, self.inspection_type
        )
        self.total_datasets = len(self.dataset_jobs)

    def update_dataset_progress(
        self,
        dataset_path: str,
        status: JobStatus,
        progress: float = 0.0,
        result: Any = None,
        error: str = None,
    ):
        """Update progress for a specific dataset job."""
        if dataset_path not in self.dataset_jobs:
            return

        job = self.dataset_jobs[dataset_path]
        old_status = job.status
        job.status = status
        job.progress = progress
        if result is not None:
            job.result = result
        if error is not None:
            job.error = error

        # Update counters if status changed to completed/failed
        if old_status != JobStatus.COMPLETED and status == JobStatus.COMPLETED:
            self.completed_datasets += 1
        elif old_status != JobStatus.FAILED and status == JobStatus.FAILED:
            self.failed_datasets += 1

        # Update overall progress
        self._update_overall_progress()

    def _update_overall_progress(self):
        """Update overall progress based on dataset job statuses."""
        if self.total_datasets == 0:
            self.progress = 0.0
            return

        if self.status == RepoJobStatus.DISCOVERING_DATASETS:
            self.progress = 5.0  # Fixed progress during discovery
        elif self.status == RepoJobStatus.PROCESSING_DATASETS:
            # Progress based on completed datasets (reserve 20% for aggregation)
            dataset_progress = (
                self.completed_datasets + self.failed_datasets
            ) / self.total_datasets
            self.progress = 10.0 + (dataset_progress * 70.0)  # 10-80%
        elif self.status == RepoJobStatus.AGGREGATING_RESULTS:
            self.progress = 85.0  # Fixed progress during aggregation
        elif self.status == RepoJobStatus.COMPLETED:
            self.progress = 100.0
        elif self.status == RepoJobStatus.FAILED:
            self.progress = 0.0

    def get_dataset_statuses(self) -> List[Dict[str, Any]]:
        """Get status of all dataset jobs."""
        return [
            {
                "dataset_path": path,
                "status": job.status.value,
                "progress": job.progress,
                "error": job.error,
                "has_result": job.result is not None,
            }
            for path, job in self.dataset_jobs.items()
        ]

    def to_dict(self) -> dict:
        return {
            "repo": self.repo,
            "branch": self.branch,
            "inspection_type": self.inspection_type,
            "status": self.status.value,
            "progress": self.progress,
            "message": self.message,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat()
            if self.completed_at
            else None,
            "elapsed_seconds": self.elapsed_seconds,
            "error": self.error,
            "total_datasets": self.total_datasets,
            "completed_datasets": self.completed_datasets,
            "failed_datasets": self.failed_datasets,
            "dataset_jobs": self.get_dataset_statuses(),
        }


class RepoJobManager:
    """Manages repo-level inspection jobs."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized") and self._initialized:
            return
        self._initialized = True
        self._jobs: Dict[str, RepoJobInfo] = {}
        self._job_locks: Dict[str, threading.Lock] = {}
        # Reuse the existing job manager for dataset-level jobs
        self._dataset_job_manager = JobManager()

    def get_job_info(
        self, repo: str, branch: str, inspection_type: str
    ) -> Optional[RepoJobInfo]:
        """Get information about a repo job."""
        job_key = f"{repo}:{branch}:{inspection_type}"
        return self._jobs.get(job_key)

    def start_repo_inspection(
        self, repo: str, branch: str, inspection_type: str, force: bool = False
    ) -> dict:
        """Start or get status of a repo inspection job."""
        job_key = f"{repo}:{branch}:{inspection_type}"

        # Get or create lock for this job
        if job_key not in self._job_locks:
            self._job_locks[job_key] = threading.Lock()

        with self._job_locks[job_key]:
            # Check if job exists and is running
            if job_key in self._jobs:
                job = self._jobs[job_key]

                if (
                    job.status not in [RepoJobStatus.COMPLETED, RepoJobStatus.FAILED]
                    and not force
                ):
                    return {
                        "status": "already_running",
                        "progress": job.progress,
                        "message": job.message,
                        "started_at": job.started_at.isoformat()
                        if job.started_at
                        else None,
                    }

                if job.status == RepoJobStatus.COMPLETED and not force:
                    return {
                        "status": "cached",
                        "completed_at": job.completed_at.isoformat()
                        if job.completed_at
                        else None,
                        "result_available": True,
                    }

            # Create new job
            job = RepoJobInfo(repo, branch, inspection_type)
            job.status = RepoJobStatus.DISCOVERING_DATASETS
            job.started_at = datetime.utcnow()
            job.message = "Starting repo inspection..."
            self._jobs[job_key] = job

            # Start background task
            asyncio.create_task(self._run_repo_inspection(job))

            return {
                "status": "started",
                "progress": 0,
                "message": "Repo inspection started",
                "started_at": job.started_at.isoformat(),
            }

    async def _run_repo_inspection(self, job: RepoJobInfo):
        """Run repo inspection in background."""
        try:
            # Import here to avoid circular imports
            from .orchestrator import RepoInspectionOrchestrator

            orchestrator = RepoInspectionOrchestrator(self)
            await orchestrator.run_inspection(job)

        except Exception as e:
            logger.error(f"Repo inspection failed for {job.job_key}: {str(e)}")
            job.status = RepoJobStatus.FAILED
            job.completed_at = datetime.utcnow()
            job.error = str(e)
            job.message = f"Failed: {str(e)}"

    def get_all_jobs(self) -> Dict[str, RepoJobInfo]:
        """Get all repo jobs."""
        return self._jobs.copy()


# Global instance
repo_job_manager = RepoJobManager()
