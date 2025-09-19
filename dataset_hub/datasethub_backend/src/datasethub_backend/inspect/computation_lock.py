import threading
from typing import Dict, Optional, Tuple
from contextlib import contextmanager
import logging

logger = logging.getLogger(__name__)


class ComputationLockManager:
    """
    Manages locks for computations to prevent race conditions.
    Ensures only one computation runs per dataset+inspection_type combination.
    """

    def __init__(self):
        self.locks: Dict[str, threading.Lock] = {}
        self.computation_status: Dict[str, str] = {}  # key -> computation_id
        self.lock_manager = threading.Lock()

    def get_lock_key(self, dataset_path: str, inspection_type: str) -> str:
        """Generate a unique key for a dataset and inspection type combination."""
        return f"{dataset_path}:{inspection_type}"

    @contextmanager
    def acquire_computation_lock(
        self, dataset_path: str, inspection_type: str, computation_id: str
    ):
        """
        Try to acquire lock for computation.

        Yields:
            Tuple[bool, Optional[str]]: (acquired, existing_computation_id)
                - acquired: True if lock was acquired, False if another computation is running
                - existing_computation_id: ID of the running computation if lock wasn't acquired
        """
        lock_key = self.get_lock_key(dataset_path, inspection_type)

        # Check if another computation is already running
        with self.lock_manager:
            if lock_key in self.computation_status:
                # Another computation is running
                existing_id = self.computation_status[lock_key]
                logger.info(
                    f"Computation already running for {lock_key}. "
                    f"Existing ID: {existing_id}, Requested ID: {computation_id}"
                )
                yield False, existing_id
                return

            # Acquire lock
            self.computation_status[lock_key] = computation_id
            if lock_key not in self.locks:
                self.locks[lock_key] = threading.Lock()

            logger.info(
                f"Acquired lock for {lock_key}, computation ID: {computation_id}"
            )

        # Actually hold the lock during computation
        lock = self.locks[lock_key]

        try:
            with lock:
                yield True, None
        finally:
            # Release the computation status
            with self.lock_manager:
                if lock_key in self.computation_status:
                    del self.computation_status[lock_key]
                    logger.info(
                        f"Released lock for {lock_key}, computation ID: {computation_id}"
                    )

    def is_computation_running(
        self, dataset_path: str, inspection_type: str
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if a computation is currently running for the given dataset and inspection type.

        Returns:
            Tuple[bool, Optional[str]]: (is_running, computation_id)
        """
        lock_key = self.get_lock_key(dataset_path, inspection_type)

        with self.lock_manager:
            if lock_key in self.computation_status:
                return True, self.computation_status[lock_key]
            return False, None

    def get_all_running_computations(self) -> Dict[str, str]:
        """
        Get all currently running computations.

        Returns:
            Dict mapping lock_key to computation_id
        """
        with self.lock_manager:
            return self.computation_status.copy()
