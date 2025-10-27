"""
Pydantic models for request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from enum import Enum


class JobStatus(str, Enum):
    """Job processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"


class JobSubmitResponse(BaseModel):
    """Response for job submission."""
    job_id: str = Field(..., description="Unique job identifier")
    status: JobStatus = Field(..., description="Current job status")
    message: str = Field(..., description="Status message")


class JobStatusResponse(BaseModel):
    """Response for job status query."""
    job_id: str = Field(..., description="Unique job identifier")
    status: JobStatus = Field(..., description="Current job status")
    progress: int = Field(..., ge=0, le=100, description="Progress percentage")
    message: str = Field(..., description="Status message")
    error: Optional[str] = Field(None, description="Error message if failed")


class VideoInfo(BaseModel):
    """Video metadata information."""
    width: int = Field(..., description="Video width in pixels")
    height: int = Field(..., description="Video height in pixels")
    fps: float = Field(..., description="Frames per second")
    total_frames: int = Field(..., description="Total number of frames")
    duration_seconds: float = Field(..., description="Video duration in seconds")


class DetectionSummary(BaseModel):
    """Summary of detection results."""
    total_frames_processed: int = Field(..., description="Total frames processed")
    frames_with_detection: int = Field(..., description="Number of frames with detections")
    detection_rate: float = Field(..., description="Percentage of frames with detections")


class JobResultResponse(BaseModel):
    """Response for job result query."""
    job_id: str = Field(..., description="Unique job identifier")
    status: JobStatus = Field(..., description="Current job status")
    video_info: VideoInfo = Field(..., description="Video metadata")
    frame_detections: Dict[str, List[List[float]]] = Field(
        ...,
        description="Frame detections: {frame_index: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]}"
    )
    detection_summary: DetectionSummary = Field(..., description="Detection summary statistics")


class ErrorResponse(BaseModel):
    """Error response."""
    detail: str = Field(..., description="Error message")

