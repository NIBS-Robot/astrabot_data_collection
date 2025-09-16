import logging
import uuid
from datetime import datetime
from typing import Dict, Optional, Any, List
from enum import Enum
from threading import Lock

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ComputationStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ComputationInfo(BaseModel):
    """Information about a computation job."""

    computation_id: str
    dataset_path: str
    inspection_type: str
    status: ComputationStatus
    progress: float = 0.0  # 0.0 to 1.0
    message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None
    result_path: Optional[str] = None
    error: Optional[str] = None
    parameters: Dict[str, Any] = {}


class ComputationManager:
    """
    Manages computation jobs and their status.
    Tracks progress and provides status updates.
    """

    def __init__(self):
        self.computations: Dict[str, ComputationInfo] = {}
        self.lock = Lock()

    def create_computation(
        self, dataset_path: str, inspection_type: str, parameters: Dict[str, Any] = None
    ) -> str:
        """
        Create a new computation job.

        Returns:
            computation_id
        """
        computation_id = str(uuid.uuid4())

        computation = ComputationInfo(
            computation_id=computation_id,
            dataset_path=dataset_path,
            inspection_type=inspection_type,
            status=ComputationStatus.PENDING,
            progress=0.0,
            message="Computation queued",
            started_at=datetime.now(),
            parameters=parameters or {},
        )

        with self.lock:
            self.computations[computation_id] = computation

        logger.info(
            f"Created computation {computation_id} for {dataset_path}/{inspection_type}"
        )
        return computation_id

    def update_status(
        self,
        computation_id: str,
        status: Optional[ComputationStatus] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        result_path: Optional[str] = None,
        error: Optional[str] = None,
    ) -> bool:
        """
        Update the status of a computation.

        Returns:
            True if updated successfully, False if computation not found
        """
        with self.lock:
            if computation_id not in self.computations:
                logger.warning(f"Computation {computation_id} not found")
                return False

            computation = self.computations[computation_id]

            if status is not None:
                computation.status = status

                # Set completed_at if computation is done
                if status in [ComputationStatus.COMPLETED, ComputationStatus.FAILED]:
                    computation.completed_at = datetime.now()

            if progress is not None:
                computation.progress = max(0.0, min(1.0, progress))  # Clamp to [0, 1]

            if message is not None:
                computation.message = message

            if result_path is not None:
                computation.result_path = result_path

            if error is not None:
                computation.error = error

            logger.debug(
                f"Updated computation {computation_id}: "
                f"status={computation.status}, progress={computation.progress:.2f}"
            )

        return True

    def get_computation_status(self, computation_id: str) -> Optional[ComputationInfo]:
        """
        Get the status of a computation.

        Returns:
            ComputationInfo if found, None otherwise
        """
        with self.lock:
            return self.computations.get(computation_id)

    def get_computation_by_dataset(
        self, dataset_path: str, inspection_type: str
    ) -> Optional[ComputationInfo]:
        """
        Get the latest computation for a dataset and inspection type.

        Returns:
            Most recent ComputationInfo if found, None otherwise
        """
        with self.lock:
            matching_computations = [
                comp
                for comp in self.computations.values()
                if comp.dataset_path == dataset_path
                and comp.inspection_type == inspection_type
            ]

            if not matching_computations:
                return None

            # Return the most recent one
            return max(matching_computations, key=lambda c: c.started_at)

    def list_computations(
        self,
        dataset_path: Optional[str] = None,
        status: Optional[ComputationStatus] = None,
    ) -> List[ComputationInfo]:
        """
        List computations with optional filters.

        Args:
            dataset_path: Filter by dataset path
            status: Filter by status

        Returns:
            List of ComputationInfo objects
        """
        with self.lock:
            computations = list(self.computations.values())

            if dataset_path:
                computations = [
                    c for c in computations if c.dataset_path == dataset_path
                ]

            if status:
                computations = [c for c in computations if c.status == status]

            # Sort by started_at (most recent first)
            computations.sort(key=lambda c: c.started_at, reverse=True)

            return computations

    def cleanup_old_computations(self, max_age_seconds: int = 3600):
        """
        Remove completed/failed computations older than max_age_seconds.

        Args:
            max_age_seconds: Maximum age in seconds for completed/failed computations
        """
        current_time = datetime.now()

        with self.lock:
            to_remove = []

            for comp_id, comp in self.computations.items():
                if comp.status in [
                    ComputationStatus.COMPLETED,
                    ComputationStatus.FAILED,
                ]:
                    if comp.completed_at:
                        age = (current_time - comp.completed_at).total_seconds()
                        if age > max_age_seconds:
                            to_remove.append(comp_id)

            for comp_id in to_remove:
                del self.computations[comp_id]
                logger.debug(f"Cleaned up old computation {comp_id}")

            if to_remove:
                logger.info(f"Cleaned up {len(to_remove)} old computations")

    def estimate_computation_time(
        self, dataset_path: str, inspection_type: str
    ) -> Optional[float]:
        """
        Estimate computation time based on historical data.

        Returns:
            Estimated time in seconds, or None if no data available
        """
        with self.lock:
            completed_computations = [
                comp
                for comp in self.computations.values()
                if (
                    comp.dataset_path == dataset_path
                    and comp.inspection_type == inspection_type
                    and comp.status == ComputationStatus.COMPLETED
                    and comp.completed_at
                )
            ]

            if not completed_computations:
                # Default estimates based on inspection type
                default_estimates = {
                    "eef": 30.0,  # 30 seconds for EEF processing
                    "joint_angles": 45.0,
                    "gripper_states": 20.0,
                }
                return default_estimates.get(inspection_type, 60.0)

            # Calculate average computation time
            total_time = 0.0
            count = 0

            for comp in completed_computations:
                duration = (comp.completed_at - comp.started_at).total_seconds()
                total_time += duration
                count += 1

            return total_time / count if count > 0 else None
