"""Singleton job manager for inspection tasks."""

import asyncio
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Optional, Callable, Any
from datetime import datetime
from enum import Enum
import threading
import logging
import multiprocessing

logger = logging.getLogger(__name__)


class JobStatus(Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class JobInfo:
    """Information about a running or completed job."""

    def __init__(self, dataset_path: str, inspection_type: str):
        self.dataset_path = dataset_path
        self.inspection_type = inspection_type
        self.status = JobStatus.IDLE
        self.progress = 0.0
        self.message = ""
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.error: Optional[str] = None
        self.result: Optional[Any] = None

    @property
    def job_key(self) -> str:
        return f"{self.dataset_path}:{self.inspection_type}"

    @property
    def elapsed_seconds(self) -> float:
        if self.started_at:
            end_time = self.completed_at or datetime.utcnow()
            return (end_time - self.started_at).total_seconds()
        return 0.0

    def to_dict(self) -> dict:
        return {
            "dataset_path": self.dataset_path,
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
        }


class JobManager:
    """Manages inspection jobs with singleton pattern per dataset-inspection pair."""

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
        if self._initialized:
            return
        self._initialized = True
        self._jobs: Dict[str, JobInfo] = {}
        self._job_locks: Dict[str, threading.Lock] = {}
        self._inspection_handlers: Dict[str, Callable] = {}
        # Create process pool with limited workers
        self._process_pool = ProcessPoolExecutor(
            max_workers=min(2, multiprocessing.cpu_count() - 1)
        )

    def register_inspection(self, inspection_type: str, handler: Callable):
        """Register a handler function for an inspection type."""
        self._inspection_handlers[inspection_type] = handler

    def get_job_info(
        self, dataset_path: str, inspection_type: str
    ) -> Optional[JobInfo]:
        """Get information about a job."""
        job_key = f"{dataset_path}:{inspection_type}"
        return self._jobs.get(job_key)

    def start_inspection(
        self, dataset_path: str, inspection_type: str, force: bool = False
    ) -> dict:
        """Start or get status of an inspection job."""
        job_key = f"{dataset_path}:{inspection_type}"

        # Get or create lock for this job
        if job_key not in self._job_locks:
            self._job_locks[job_key] = threading.Lock()

        with self._job_locks[job_key]:
            # Check if job exists and is running
            if job_key in self._jobs:
                job = self._jobs[job_key]

                if job.status == JobStatus.RUNNING and not force:
                    return {
                        "status": "already_running",
                        "progress": job.progress,
                        "message": job.message,
                        "started_at": job.started_at.isoformat()
                        if job.started_at
                        else None,
                    }

                if job.status == JobStatus.COMPLETED and not force:
                    return {
                        "status": "cached",
                        "completed_at": job.completed_at.isoformat()
                        if job.completed_at
                        else None,
                        "result_available": True,
                    }

            # Create new job
            job = JobInfo(dataset_path, inspection_type)
            job.status = JobStatus.RUNNING
            job.started_at = datetime.utcnow()
            job.message = "Starting inspection..."
            self._jobs[job_key] = job

            # Start background task
            asyncio.create_task(self._run_inspection(job))

            return {
                "status": "started",
                "progress": 0,
                "message": "Inspection started",
                "started_at": job.started_at.isoformat(),
            }

    async def _run_inspection(self, job: JobInfo):
        """Run inspection in background using a separate process."""
        import traceback
        from .compute_wrapper import run_inspection_in_process

        try:
            # Update status
            job.progress = 5
            job.message = "Starting computation in separate process..."

            # Run in process pool
            future = self._process_pool.submit(
                run_inspection_in_process, job.inspection_type, job.dataset_path
            )

            # Poll the future periodically without blocking
            while not future.done():
                await asyncio.sleep(0.5)  # Check every 500ms
                # Could update progress here if we had inter-process communication

            # Get result from process
            result, metadata = future.result(timeout=300)  # 5 minute timeout

            # Update job with results
            job.result = result
            job.status = JobStatus.COMPLETED
            job.completed_at = datetime.utcnow()
            job.progress = 100
            job.message = "Inspection completed"

            # Store metadata for correct episodes_processed reporting
            if metadata and "episodes_processed" in metadata:
                if job.result is None:
                    job.result = {}
                job.result["_episodes_processed"] = metadata["episodes_processed"]

        except Exception as e:
            # Get detailed error information
            error_type = type(e).__name__
            error_message = str(e)
            error_traceback = traceback.format_exc()

            logger.error(
                f"Inspection failed for {job.job_key}: {error_type}: {error_message}\n{error_traceback}"
            )

            job.status = JobStatus.FAILED
            job.completed_at = datetime.utcnow()

            # Create detailed error message
            job.error = f"{error_type}: {error_message}"
            job.message = f"Failed to compute: {error_message}"

    def get_all_jobs(self) -> Dict[str, JobInfo]:
        """Get all jobs."""
        return self._jobs.copy()

    def shutdown(self):
        """Shutdown the process pool gracefully."""
        if hasattr(self, "_process_pool"):
            self._process_pool.shutdown(wait=True)


# Global instance
job_manager = JobManager()
