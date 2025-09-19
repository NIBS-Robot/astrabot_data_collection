from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any
from datetime import datetime
from enum import Enum


EpisodeQuality = Literal["smooth", "fail", "corrected", "unknown"]


class StartEnd(BaseModel):
    start_frame: int
    end_frame: int


class FeatureMeta(BaseModel):
    dtype: str
    shape: list[int]
    names: list[str] | None = None


class InfoMeta(BaseModel):
    codebase_version: str
    robot_type: str
    total_episodes: int
    total_frames: int
    total_tasks: int
    total_videos: int
    data_path: str
    video_path: str
    features: dict[str, FeatureMeta]


class SkillMeta(BaseModel):
    arguments: dict
    grounded: bool
    initial_condition: str
    instruction: str
    metadata: dict
    robot_type: str
    skill_description: str
    skill_id: str
    terminal_conditions_set: str


class DatasetInfo(BaseModel):
    info_meta: dict
    info_meta_obj: InfoMeta | None
    skill_meta: dict[str, SkillMeta]


class DatasetResponse(BaseModel):
    path: str
    exists: bool
    dataset_info: Optional[DatasetInfo] = None
    error: Optional[str] = None


class SkillInfo(BaseModel):
    skill_sequence: list[str]
    skill_quality: list[str]
    breakpoints: list[int]


class FrameLabel(BaseModel):
    skill: SkillInfo


class EpisodeInfoMeta(BaseModel):
    episode_index: int
    tasks: list[str]
    length: int
    collector_name: str
    quality: EpisodeQuality
    collection_time: str
    frame_labels: FrameLabel
    start_end: StartEnd | None = None
    segments: dict[str, list[tuple[int, int]]] = Field(
        default_factory=dict,
        description="Segments of the episode, keyed by categories, each containing a list of tuples of (start_frame, end_frame)",
    )
    reviewer: str | None = None
    reviewer_timestamp: str | None = None


class EpisodeInfo(BaseModel):
    meta: dict
    meta_obj: EpisodeInfoMeta
    videos_path: dict[str, str]
    parquet_path: str


class EpisodeResponse(BaseModel):
    episode_id: str
    dataset_path: str
    exists: bool
    episode_info: Optional[EpisodeInfo] = None
    error: Optional[str] = None


class UpdateEpisodeRequest(BaseModel):
    quality: EpisodeQuality | None = Field(description="Quality of the episode")
    start_end: StartEnd | None = Field(
        description="Start and end frame of the episode", default=None
    )


class UpdateEpisodeResponse(BaseModel):
    episode_id: str
    dataset_path: str
    success: bool
    error: Optional[str] = None


class AllEpisodesResponse(BaseModel):
    """Response model for fetching all episode metadata"""

    dataset_path: str
    total_episodes: int
    episodes: List[EpisodeInfoMeta]
    error: Optional[str] = None


class BulkUpdateEpisodesRequest(BaseModel):
    """Request model for bulk updating episode metadata"""

    episodes: List[EpisodeInfoMeta]
    reviewer_email: str
    commit_message: Optional[str] = None  # Optional commit message for LakeFS
    branch: Optional[str] = "main"  # LakeFS branch to commit to


class BulkUpdateEpisodesResponse(BaseModel):
    """Response model for bulk update operation"""

    dataset_path: str
    updated_count: int
    updated_episodes: List[EpisodeInfoMeta]
    success: bool
    error: Optional[str] = None
    commit_id: Optional[str] = None  # LakeFS commit ID if committed


class FileObject(BaseModel):
    """Represents a file or directory object in S3 storage"""

    name: str
    path: str
    size: int
    created_at: datetime
    modified_at: datetime
    is_file: bool
    is_directory: bool
    is_dataset: Optional[bool] = None


class DirectoryListingResponse(BaseModel):
    """Response model for directory listing endpoint"""

    path: str
    recursive: bool
    total_objects: int
    objects: List[FileObject]


class ComputationStatusEnum(str, Enum):
    """Status of a computation job"""

    CACHED = "cached"
    STARTED = "started"
    ALREADY_RUNNING = "already_running"
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ComputeInspectionRequest(BaseModel):
    """Request model for computing inspection"""

    dataset_path: str
    inspection_type: str
    force_refresh: bool = False
    parameters: Dict[str, Any] = Field(default_factory=dict)


class ComputeInspectionResponse(BaseModel):
    """Response model for compute inspection endpoint"""

    computation_id: Optional[str] = None
    status: str  # "cached", "started", "already_running"
    cached_result: Optional[Dict[str, Any]] = None
    message: Optional[str] = None


class InspectionResultRequest(BaseModel):
    """Request parameters for getting inspection result"""

    dataset_path: str
    inspection_type: str


class InspectionResultResponse(BaseModel):
    """Response model for inspection result endpoint"""

    status: str  # "available", "computing", "not_found"
    result: Optional[Dict[str, Any]] = None
    computation_id: Optional[str] = None


class ComputationStatusResponse(BaseModel):
    """Response model for computation status endpoint"""

    computation_id: str
    status: str
    progress: float
    message: Optional[str] = None
    dataset_path: str
    inspection_type: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    result_path: Optional[str] = None
    error: Optional[str] = None


class ComputationListResponse(BaseModel):
    """Response model for listing computations"""

    computations: List[Dict[str, Any]]


class InspectionListResponse(BaseModel):
    """Response model for listing cached inspections"""

    inspections: List[Dict[str, Any]]


class DeleteCacheResponse(BaseModel):
    """Response model for delete cache endpoint"""

    deleted: bool
    freed_bytes: int
    files_deleted: Optional[int] = None
    error: Optional[str] = None
