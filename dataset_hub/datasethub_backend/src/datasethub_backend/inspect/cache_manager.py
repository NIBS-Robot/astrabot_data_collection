import json
import logging
from datetime import datetime
from typing import Optional, Dict, Any, List
import io

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class InspectionMetadata(BaseModel):
    """Metadata for a cached inspection result."""

    inspection_type: str
    computed_at: datetime
    computation_time_seconds: float
    dataset_modified_at: Optional[datetime] = None
    parameters: Dict[str, Any]
    version: str
    result_files: List[str]
    size_bytes: int
    dataset_checksum: Optional[str] = None


class CachedResult(BaseModel):
    """Represents a cached inspection result."""

    result_path: str
    metadata: InspectionMetadata
    stale: bool = False

    def to_dict(self) -> dict:
        return {
            "result_path": self.result_path,
            "computed_at": self.metadata.computed_at.isoformat(),
            "computation_time_seconds": self.metadata.computation_time_seconds,
            "stale": self.stale,
            "parameters": self.metadata.parameters,
        }


class InspectionCacheManager:
    """
    Manages cached inspection results for datasets.
    Stores results and metadata in the dataset's inspect/ directory.
    """

    VERSION = "1.0.0"

    def __init__(self, storage):
        """
        Initialize the cache manager.

        Args:
            storage: Storage backend instance (S3Storage)
        """
        self.storage = storage

    def _get_cache_path(self, dataset_path: str, inspection_type: str) -> str:
        """Get the base path for cached results."""
        return f"{dataset_path}/inspect/{inspection_type}"

    def _get_metadata_path(self, dataset_path: str, inspection_type: str) -> str:
        """Get the path for the metadata file."""
        return f"{self._get_cache_path(dataset_path, inspection_type)}/metadata.json"

    def _get_result_path(self, dataset_path: str, inspection_type: str) -> str:
        """Get the path for the result file."""
        return f"{self._get_cache_path(dataset_path, inspection_type)}/result.rrd"

    def get_cached_result(
        self, dataset_path: str, inspection_type: str
    ) -> Optional[CachedResult]:
        """
        Retrieve cached result for a dataset and inspection type.

        Returns:
            CachedResult if exists, None otherwise
        """
        metadata_path = self._get_metadata_path(dataset_path, inspection_type)
        result_path = self._get_result_path(dataset_path, inspection_type)

        try:
            # Check if metadata exists
            if not self.storage.object_exists(metadata_path):
                logger.info(
                    f"No cached result found for {dataset_path}/{inspection_type}"
                )
                return None

            # Read metadata
            metadata_content = self.storage.read_file_content(metadata_path)
            if isinstance(metadata_content, bytes):
                metadata_content = metadata_content.decode("utf-8")

            metadata_dict = json.loads(metadata_content)
            # Convert ISO format string back to datetime
            metadata_dict["computed_at"] = datetime.fromisoformat(
                metadata_dict["computed_at"]
            )
            if metadata_dict.get("dataset_modified_at"):
                metadata_dict["dataset_modified_at"] = datetime.fromisoformat(
                    metadata_dict["dataset_modified_at"]
                )

            metadata = InspectionMetadata(**metadata_dict)

            # Check if result file exists
            if not self.storage.object_exists(result_path):
                logger.warning(
                    f"Metadata exists but result file missing for {dataset_path}/{inspection_type}"
                )
                return None

            # Check staleness
            stale = self._check_staleness(dataset_path, metadata)

            return CachedResult(result_path=result_path, metadata=metadata, stale=stale)

        except Exception as e:
            logger.error(f"Error retrieving cached result: {str(e)}")
            return None

    def save_result(
        self,
        dataset_path: str,
        inspection_type: str,
        result_data: bytes,
        computation_time_seconds: float,
        parameters: Dict[str, Any],
    ) -> bool:
        """
        Save inspection result to cache.

        Args:
            dataset_path: Path to the dataset
            inspection_type: Type of inspection (e.g., 'eef')
            result_data: Binary data of the result (e.g., .rrd file)
            computation_time_seconds: Time taken to compute
            parameters: Parameters used for computation

        Returns:
            True if saved successfully, False otherwise
        """
        try:
            result_path = self._get_result_path(dataset_path, inspection_type)
            metadata_path = self._get_metadata_path(dataset_path, inspection_type)

            # Save result file
            self.storage.upload_fileobj(io.BytesIO(result_data), result_path)

            # Get dataset modification time
            dataset_modified_at = self._get_dataset_modification_time(dataset_path)

            # Create metadata
            metadata = InspectionMetadata(
                inspection_type=inspection_type,
                computed_at=datetime.now(),
                computation_time_seconds=computation_time_seconds,
                dataset_modified_at=dataset_modified_at,
                parameters=parameters,
                version=self.VERSION,
                result_files=[result_path],
                size_bytes=len(result_data),
                dataset_checksum=None,  # Can be implemented later for more robust staleness check
            )

            # Save metadata
            metadata_dict = metadata.model_dump()
            # Convert datetime to ISO format for JSON serialization
            metadata_dict["computed_at"] = metadata_dict["computed_at"].isoformat()
            if metadata_dict.get("dataset_modified_at"):
                metadata_dict["dataset_modified_at"] = metadata_dict[
                    "dataset_modified_at"
                ].isoformat()

            metadata_json = json.dumps(metadata_dict, indent=2)
            self.storage.upload_fileobj(
                io.BytesIO(metadata_json.encode("utf-8")), metadata_path
            )

            logger.info(f"Saved cached result for {dataset_path}/{inspection_type}")
            return True

        except Exception as e:
            logger.error(f"Error saving cached result: {str(e)}")
            return False

    def delete_cache(self, dataset_path: str, inspection_type: str) -> Dict[str, Any]:
        """
        Delete cached result for a dataset and inspection type.

        Returns:
            Dict with deletion status and freed bytes
        """
        try:
            cache_path = self._get_cache_path(dataset_path, inspection_type)

            # Get size before deletion
            total_size = 0
            objects = self.storage.list_objects(cache_path, recursive=True)
            for obj in objects:
                if obj.is_file:
                    total_size += obj.size

            # Delete all files in the cache directory
            deleted_count = 0
            for obj in objects:
                if obj.is_file:
                    try:
                        self.storage.delete_object(obj.path)
                        deleted_count += 1
                    except Exception as e:
                        logger.warning(f"Failed to delete {obj.path}: {str(e)}")

            logger.info(
                f"Deleted {deleted_count} files, freed {total_size} bytes for {dataset_path}/{inspection_type}"
            )

            return {
                "deleted": deleted_count > 0,
                "freed_bytes": total_size,
                "files_deleted": deleted_count,
            }

        except Exception as e:
            logger.error(f"Error deleting cache: {str(e)}")
            return {"deleted": False, "freed_bytes": 0, "error": str(e)}

    def list_cached_inspections(self, dataset_path: str) -> List[Dict[str, Any]]:
        """
        List all cached inspections for a dataset.

        Returns:
            List of inspection information
        """
        inspections = []

        try:
            inspect_path = f"{dataset_path}/inspect"

            # Check if inspect directory exists
            if not self.storage.object_exists(inspect_path):
                return inspections

            # List all subdirectories (inspection types)
            objects = self.storage.list_objects(inspect_path, recursive=False)

            for obj in objects:
                if not obj.is_file:  # It's a directory
                    inspection_type = obj.name
                    cached_result = self.get_cached_result(
                        dataset_path, inspection_type
                    )

                    if cached_result:
                        inspections.append(
                            {
                                "type": inspection_type,
                                "cached": True,
                                "computed_at": cached_result.metadata.computed_at.isoformat(),
                                "stale": cached_result.stale,
                                "result_path": cached_result.result_path,
                                "size_bytes": cached_result.metadata.size_bytes,
                            }
                        )

            return inspections

        except Exception as e:
            logger.error(f"Error listing cached inspections: {str(e)}")
            return inspections

    def _check_staleness(self, dataset_path: str, metadata: InspectionMetadata) -> bool:
        """
        Check if cached result is stale.

        A result is considered stale if:
        - The dataset has been modified after the computation
        - The computation version doesn't match current version
        """
        # Check version
        if metadata.version != self.VERSION:
            return True

        # Check dataset modification time
        if metadata.dataset_modified_at:
            current_modified_time = self._get_dataset_modification_time(dataset_path)
            if (
                current_modified_time
                and current_modified_time > metadata.dataset_modified_at
            ):
                return True

        return False

    def _get_dataset_modification_time(self, dataset_path: str) -> Optional[datetime]:
        """
        Get the last modification time of the dataset.

        For now, checks the episodes.jsonl file modification time.
        """
        try:
            episodes_path = f"{dataset_path}/meta/episodes.jsonl"
            if self.storage.object_exists(episodes_path):
                metadata = self.storage.get_object_metadata(episodes_path)
                if metadata and "last_modified" in metadata:
                    return metadata["last_modified"]
        except Exception as e:
            logger.warning(f"Could not get dataset modification time: {str(e)}")

        return None
