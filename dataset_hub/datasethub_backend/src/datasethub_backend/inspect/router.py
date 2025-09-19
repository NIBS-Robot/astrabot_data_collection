import logging
import uuid
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from fastapi.responses import StreamingResponse

from ..models import (
    ComputeInspectionRequest,
    ComputeInspectionResponse,
    InspectionResultResponse,
    ComputationStatusResponse,
    ComputationListResponse,
    InspectionListResponse,
    DeleteCacheResponse,
    ComputationStatusEnum,
)
from ..config import get_storage
from .computation_lock import ComputationLockManager
from .cache_manager import InspectionCacheManager
from .computation_manager import ComputationManager, ComputationStatus
from .eef_processor import EEFProcessor

logger = logging.getLogger(__name__)

# Create router
inspect_router = APIRouter(prefix="/api/v1/inspect", tags=["Inspect"])

# Initialize managers (these are singletons for the application)
lock_manager = ComputationLockManager()
computation_manager = ComputationManager()


@inspect_router.post("/compute", response_model=ComputeInspectionResponse)
async def compute_inspection(
    request: ComputeInspectionRequest, background_tasks: BackgroundTasks
):
    """
    Compute or retrieve cached inspection result.

    This endpoint:
    1. Checks cache first (unless force_refresh is True)
    2. Returns cached result if available and not stale
    3. Starts new computation if needed (with lock to prevent duplicates)
    4. Returns computation ID for polling if computation starts
    """
    try:
        storage = get_storage()
        cache_manager = InspectionCacheManager(storage)

        # Step 1: Check cache first (unless force_refresh)
        if not request.force_refresh:
            cached_result = cache_manager.get_cached_result(
                request.dataset_path, request.inspection_type
            )

            if cached_result and not cached_result.stale:
                logger.info(
                    f"Returning cached result for {request.dataset_path}/{request.inspection_type}"
                )
                return ComputeInspectionResponse(
                    computation_id=None,
                    status=ComputationStatusEnum.CACHED,
                    cached_result=cached_result.to_dict(),
                )

        # Step 2: Try to acquire computation lock
        computation_id = str(uuid.uuid4())

        with lock_manager.acquire_computation_lock(
            request.dataset_path, request.inspection_type, computation_id
        ) as (acquired, existing_id):
            if not acquired:
                # Another computation is already running
                logger.info(
                    f"Computation already running for {request.dataset_path}/{request.inspection_type}"
                )
                return ComputeInspectionResponse(
                    computation_id=existing_id,
                    status=ComputationStatusEnum.ALREADY_RUNNING,
                    message="Another computation is in progress for this dataset and inspection type",
                )

            # Step 3: Create computation record
            computation_id = computation_manager.create_computation(
                request.dataset_path, request.inspection_type, request.parameters
            )

            # Step 4: Start computation in background
            background_tasks.add_task(
                run_inspection_computation,
                computation_id,
                request.dataset_path,
                request.inspection_type,
                request.parameters,
            )

            logger.info(
                f"Started computation {computation_id} for {request.dataset_path}/{request.inspection_type}"
            )

            return ComputeInspectionResponse(
                computation_id=computation_id,
                status=ComputationStatusEnum.STARTED,
                message="Computation started successfully",
            )

    except Exception as e:
        logger.error(f"Error in compute_inspection: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@inspect_router.get("/result", response_model=InspectionResultResponse)
async def get_inspection_result(
    dataset_path: str = Query(..., description="Path to the dataset"),
    inspection_type: str = Query(..., description="Type of inspection"),
):
    """
    Get inspection result (read-only).

    Returns:
    - Cached result if available
    - Computation status if currently computing
    - Not found if no result and no computation running
    """
    try:
        storage = get_storage()
        cache_manager = InspectionCacheManager(storage)

        # Check for cached result
        cached_result = cache_manager.get_cached_result(dataset_path, inspection_type)

        if cached_result:
            return InspectionResultResponse(
                status="available", result=cached_result.to_dict()
            )

        # Check if computation is running
        is_running, computation_id = lock_manager.is_computation_running(
            dataset_path, inspection_type
        )

        if is_running:
            return InspectionResultResponse(
                status="computing", computation_id=computation_id
            )

        # No result and no computation
        return InspectionResultResponse(status="not_found")

    except Exception as e:
        logger.error(f"Error getting inspection result: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@inspect_router.get(
    "/status/{computation_id}", response_model=ComputationStatusResponse
)
async def get_computation_status(computation_id: str):
    """
    Get the status of a specific computation job.

    Used for polling computation progress.
    """
    try:
        computation = computation_manager.get_computation_status(computation_id)

        if not computation:
            raise HTTPException(
                status_code=404, detail=f"Computation {computation_id} not found"
            )

        return ComputationStatusResponse(
            computation_id=computation.computation_id,
            status=computation.status,
            progress=computation.progress,
            message=computation.message,
            dataset_path=computation.dataset_path,
            inspection_type=computation.inspection_type,
            started_at=computation.started_at,
            completed_at=computation.completed_at,
            result_path=computation.result_path,
            error=computation.error,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting computation status: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@inspect_router.get("/computations", response_model=ComputationListResponse)
async def list_computations(
    dataset_path: Optional[str] = Query(None, description="Filter by dataset path"),
    status: Optional[str] = Query(None, description="Filter by status"),
):
    """
    List all computations with optional filters.

    Useful for monitoring all ongoing computations.
    """
    try:
        # Convert status string to enum if provided
        status_enum = None
        if status:
            try:
                status_enum = ComputationStatus(status)
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid status: {status}")

        computations = computation_manager.list_computations(
            dataset_path=dataset_path, status=status_enum
        )

        # Convert to dict for response
        computations_dict = [
            {
                "computation_id": c.computation_id,
                "dataset_path": c.dataset_path,
                "inspection_type": c.inspection_type,
                "status": c.status,
                "progress": c.progress,
                "started_at": c.started_at.isoformat(),
                "message": c.message,
            }
            for c in computations
        ]

        return ComputationListResponse(computations=computations_dict)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing computations: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@inspect_router.get("/list/{path:path}", response_model=InspectionListResponse)
async def list_cached_inspections(path: str):
    """
    List all cached inspections for a dataset.

    Shows what inspections are available and their staleness status.
    """
    try:
        storage = get_storage()
        cache_manager = InspectionCacheManager(storage)

        clean_path = path.strip("/")
        inspections = cache_manager.list_cached_inspections(clean_path)

        return InspectionListResponse(inspections=inspections)

    except Exception as e:
        logger.error(f"Error listing cached inspections: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@inspect_router.delete("/cache", response_model=DeleteCacheResponse)
async def delete_cached_inspection(
    dataset_path: str = Query(..., description="Path to the dataset"),
    inspection_type: str = Query(..., description="Type of inspection"),
):
    """
    Delete cached inspection result.

    Frees up storage space by removing cached results.
    """
    try:
        storage = get_storage()
        cache_manager = InspectionCacheManager(storage)

        result = cache_manager.delete_cache(dataset_path, inspection_type)

        return DeleteCacheResponse(
            deleted=result["deleted"],
            freed_bytes=result["freed_bytes"],
            files_deleted=result.get("files_deleted"),
            error=result.get("error"),
        )

    except Exception as e:
        logger.error(f"Error deleting cache: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@inspect_router.get("/download/{path:path}")
async def download_inspection_result(path: str):
    """
    Download the inspection result file directly.

    Returns the .rrd file as a streaming response.
    """
    try:
        storage = get_storage()
        clean_path = path.strip("/")

        # Check if file exists
        if not storage.object_exists(clean_path):
            raise HTTPException(
                status_code=404, detail=f"Inspection result not found: {path}"
            )

        # Get file stream
        file_stream = storage.get_file_stream(clean_path)

        # Extract filename from path
        filename = clean_path.split("/")[-1]

        return StreamingResponse(
            file_stream.iter_chunks(chunk_size=8192),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading inspection result: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


async def run_inspection_computation(
    computation_id: str, dataset_path: str, inspection_type: str, parameters: dict
):
    """
    Background task that actually runs the computation.

    This function is executed in the background and updates
    the computation status as it progresses.
    """
    storage = get_storage()
    cache_manager = InspectionCacheManager(storage)

    try:
        # Update status to running
        computation_manager.update_status(
            computation_id,
            status=ComputationStatus.RUNNING,
            message="Starting computation",
        )

        # Run the appropriate processor
        if inspection_type == "eef":
            processor = EEFProcessor(storage, computation_manager)
            result_data, computation_time = processor.process(
                dataset_path, computation_id, parameters
            )
        else:
            raise ValueError(f"Unknown inspection type: {inspection_type}")

        # Save to cache
        success = cache_manager.save_result(
            dataset_path, inspection_type, result_data, computation_time, parameters
        )

        if not success:
            raise Exception("Failed to save result to cache")

        # Get result path
        result_path = cache_manager._get_result_path(dataset_path, inspection_type)

        # Update status to completed
        computation_manager.update_status(
            computation_id,
            status=ComputationStatus.COMPLETED,
            result_path=result_path,
            message="Computation completed successfully",
        )

        logger.info(f"Computation {computation_id} completed successfully")

    except Exception as e:
        logger.error(f"Computation {computation_id} failed: {str(e)}")
        computation_manager.update_status(
            computation_id,
            status=ComputationStatus.FAILED,
            error=str(e),
            message=f"Computation failed: {str(e)}",
        )
