"""
FastAPI backend for Logo Detection service.
Provides REST API endpoints for video processing with concurrent execution.
"""

import logging
from pathlib import Path
from typing import Optional
import shutil
import uuid

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.models import HealthResponse, JobSubmitResponse, JobStatusResponse, JobResultResponse, JobStatus
from app.job_manager import job_manager

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(title=settings.api_title, version=settings.api_version, description=settings.api_description)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allow_origins,
    allow_credentials=settings.allow_credentials,
    allow_methods=settings.allow_methods,
    allow_headers=settings.allow_headers,
)


@app.on_event("startup")
async def startup():
    """Initialize services on startup."""
    logger.info("=" * 80)
    logger.info(f"Starting {settings.api_title} v{settings.api_version}")
    logger.info(f"Max concurrent workers: {settings.max_workers}")
    logger.info(f"Debug mode: {settings.debug}")
    logger.info("=" * 80)


@app.on_event("shutdown")
async def shutdown():
    """Cleanup on shutdown."""
    logger.info("Shutting down application...")
    job_manager.shutdown(wait=True)
    logger.info("Application shutdown complete")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint to verify the service is running.

    Returns:
        HealthResponse with status "healthy"
    """
    return HealthResponse(status="healthy")


@app.post(
    "/api/v1/process", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED, tags=["Processing"]
)
async def submit_job(
    logo: UploadFile = File(..., description="Logo image file (JPG/PNG)"),
    video: UploadFile = File(..., description="Video file (MP4/AVI/MOV)"),
):
    """
    Submit a video processing job.

    Accepts a logo image and video file, and returns a job ID for tracking.
    The video will be processed asynchronously using available workers.

    Args:
        logo: Logo image file to detect
        video: Video file to process

    Returns:
        JobSubmitResponse with job_id and status

    Raises:
        HTTPException: If files are invalid or missing
    """
    logger.info(f"Received job submission: logo={logo.filename}, video={video.filename}")

    # Validate file extensions
    logo_ext = Path(logo.filename).suffix.lower()
    video_ext = Path(video.filename).suffix.lower()

    if logo_ext not in settings.allowed_image_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid logo file type. Allowed: {settings.allowed_image_extensions}",
        )

    if video_ext not in settings.allowed_video_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid video file type. Allowed: {settings.allowed_video_extensions}",
        )

    try:
        # Generate unique filenames
        unique_id = str(uuid.uuid4())
        logo_filename = f"{unique_id}_logo{logo_ext}"
        video_filename = f"{unique_id}_video{video_ext}"

        logo_path = settings.temp_dir / logo_filename
        video_path = settings.temp_dir / video_filename

        # Save uploaded files
        logger.info(f"Saving files: {logo_path}, {video_path}")

        with open(logo_path, "wb") as f:
            shutil.copyfileobj(logo.file, f)

        with open(video_path, "wb") as f:
            shutil.copyfileobj(video.file, f)

        # Create and submit job
        job_id = job_manager.create_job(logo_path, video_path)
        job_manager.submit_job(job_id)

        logger.info(f"Job {job_id} submitted successfully")

        return JobSubmitResponse(job_id=job_id, status=JobStatus.PROCESSING, message="Job submitted successfully")

    except Exception as e:
        logger.error(f"Error submitting job: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to submit job: {str(e)}")


@app.get("/api/v1/status/{job_id}", response_model=JobStatusResponse, tags=["Processing"])
async def get_job_status(job_id: str):
    """
    Get the processing status of a job.

    Args:
        job_id: Unique job identifier

    Returns:
        JobStatusResponse with current status and progress

    Raises:
        HTTPException: If job_id is not found
    """
    logger.debug(f"Status check for job {job_id}")

    job_status = job_manager.get_job_status(job_id)

    if job_status is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found")

    return JobStatusResponse(**job_status)


@app.get("/api/v1/result/{job_id}", response_model=JobResultResponse, tags=["Processing"])
async def get_job_result(job_id: str):
    """
    Get the processing result for a completed job.

    Args:
        job_id: Unique job identifier

    Returns:
        JobResultResponse with detection results

    Raises:
        HTTPException: If job not found or not completed
    """
    logger.info(f"Result request for job {job_id}")

    # Check if job exists
    job_status = job_manager.get_job_status(job_id)

    if job_status is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found")

    # Check if job is still processing
    if job_status["status"] == JobStatus.PROCESSING.value:
        raise HTTPException(status_code=status.HTTP_202_ACCEPTED, detail="Job is still processing")

    # Check if job failed
    if job_status["status"] == JobStatus.FAILED.value:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Job failed: {job_status.get('error', 'Unknown error')}",
        )

    # Get result
    result = job_manager.get_job_result(job_id)

    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job result not available")

    return JobResultResponse(**result)


@app.get("/api/v1/stats", tags=["Admin"])
async def get_stats():
    """
    Get job manager statistics.

    Returns:
        Statistics about the job processing system
    """
    stats = job_manager.get_stats()
    return stats


@app.delete("/api/v1/cleanup", tags=["Admin"])
async def cleanup_old_jobs(max_age_hours: Optional[int] = None):
    """
    Cleanup old completed jobs.

    Args:
        max_age_hours: Maximum age of jobs to keep (optional)

    Returns:
        Success message
    """
    job_manager.cleanup_old_jobs(max_age_hours)
    return {"message": "Cleanup completed"}
