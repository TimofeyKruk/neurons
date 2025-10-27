"""
Job management system with concurrent processing using ThreadPoolExecutor.
"""

import uuid
import logging
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, Future
import threading

from app.config import settings
from app.models import JobStatus
from app.video_processor import VideoProcessor

logger = logging.getLogger(__name__)


class JobData:
    """Container for job data and state."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.status = JobStatus.PENDING
        self.progress = 0
        self.message = "Job submitted successfully"
        self.error: Optional[str] = None
        self.result: Optional[Dict] = None
        self.created_at = datetime.now()
        self.completed_at: Optional[datetime] = None
        self.logo_path: Optional[Path] = None
        self.video_path: Optional[Path] = None

        # Thread-safe access
        self._lock = threading.Lock()

    def update_progress(self, progress: int, message: str):
        """Update job progress in a thread-safe manner."""
        with self._lock:
            self.progress = progress
            self.message = message

    def update_status(self, status: JobStatus, message: str = ""):
        """Update job status in a thread-safe manner."""
        with self._lock:
            self.status = status
            if message:
                self.message = message
            if status in [JobStatus.COMPLETED, JobStatus.FAILED]:
                self.completed_at = datetime.now()

    def set_error(self, error: str):
        """Set error message in a thread-safe manner."""
        with self._lock:
            self.error = error
            self.status = JobStatus.FAILED
            self.message = "Processing failed"
            self.completed_at = datetime.now()

    def set_result(self, result: Dict):
        """Set processing result in a thread-safe manner."""
        with self._lock:
            self.result = result
            self.status = JobStatus.COMPLETED
            self.progress = 100
            self.message = "Processing completed successfully"
            self.completed_at = datetime.now()

    def to_dict(self) -> Dict:
        """Convert job data to dictionary in a thread-safe manner."""
        with self._lock:
            return {
                "job_id": self.job_id,
                "status": self.status.value,
                "progress": self.progress,
                "message": self.message,
                "error": self.error,
                "result": self.result,
                "created_at": self.created_at.isoformat(),
                "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            }


class JobManager:
    """
    Manages video processing jobs with concurrent execution.
    Uses ThreadPoolExecutor with configurable number of workers.
    """

    def __init__(self, max_workers: int = None):
        """
        Initialize the job manager.

        Args:
            max_workers: Maximum number of concurrent workers (default: from settings)
        """
        self.max_workers = max_workers or settings.max_workers
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="video_processor")
        self.jobs: Dict[str, JobData] = {}
        self.futures: Dict[str, Future] = {}

        # Thread-safe access to jobs dictionary
        self._jobs_lock = threading.Lock()

        logger.info(f"JobManager initialized with {self.max_workers} workers")

    def create_job(self, logo_path: Path, video_path: Path) -> str:
        """
        Create a new processing job.

        Args:
            logo_path: Path to the logo image
            video_path: Path to the video file

        Returns:
            job_id: Unique job identifier
        """
        job_id = str(uuid.uuid4())

        job_data = JobData(job_id)
        job_data.logo_path = logo_path
        job_data.video_path = video_path

        with self._jobs_lock:
            self.jobs[job_id] = job_data

        logger.info(f"Created job {job_id}")
        return job_id

    def submit_job(self, job_id: str) -> bool:
        """
        Submit a job for processing.

        Args:
            job_id: Job identifier

        Returns:
            True if job was submitted successfully
        """
        with self._jobs_lock:
            if job_id not in self.jobs:
                logger.error(f"Job {job_id} not found")
                return False

            job_data = self.jobs[job_id]

        # Update status to processing
        job_data.update_status(JobStatus.PROCESSING, "Starting video processing")

        # Submit job to thread pool
        future = self.executor.submit(self._process_job, job_id)
        self.futures[job_id] = future

        # Add callback for job completion
        future.add_done_callback(lambda f: self._job_completed_callback(job_id, f))

        logger.info(f"Submitted job {job_id} to thread pool")
        return True

    def get_job_status(self, job_id: str) -> Optional[Dict]:
        """
        Get job status.

        Args:
            job_id: Job identifier

        Returns:
            Job status dictionary or None if not found
        """
        with self._jobs_lock:
            if job_id not in self.jobs:
                return None

            job_data = self.jobs[job_id]

        return {
            "job_id": job_id,
            "status": job_data.status.value,
            "progress": job_data.progress,
            "message": job_data.message,
            "error": job_data.error,
        }

    def get_job_result(self, job_id: str) -> Optional[Dict]:
        """
        Get job result.

        Args:
            job_id: Job identifier

        Returns:
            Job result dictionary or None if not found/not completed
        """
        with self._jobs_lock:
            if job_id not in self.jobs:
                return None

            job_data = self.jobs[job_id]

        if job_data.status != JobStatus.COMPLETED:
            return None

        return job_data.result

    def _process_job(self, job_id: str):
        """
        Process a video job (runs in worker thread).

        Args:
            job_id: Job identifier
        """
        logger.info(f"Worker thread processing job {job_id}")

        with self._jobs_lock:
            job_data = self.jobs.get(job_id)

        if not job_data:
            logger.error(f"Job {job_id} not found in worker thread")
            return

        try:
            video_processor = VideoProcessor()

            # Progress callback for video processor
            def progress_callback(current_frame: int, total_frames: int, message: str):
                progress = int((current_frame / total_frames) * 100) if total_frames > 0 else 0
                job_data.update_progress(progress, message)

            # Process video
            frame_detections, video_info = video_processor.process_video(
                logo_path=job_data.logo_path, video_path=job_data.video_path, progress_callback=progress_callback
            )

            # Calculate detection summary
            total_frames = video_info["total_frames"]
            frames_with_detection = len(frame_detections)
            detection_rate = (frames_with_detection / total_frames * 100) if total_frames > 0 else 0

            detection_summary = {
                "total_frames_processed": total_frames,
                "frames_with_detection": frames_with_detection,
                "detection_rate": round(detection_rate, 2),
            }

            # Prepare result
            result = {
                "job_id": job_id,
                "status": JobStatus.COMPLETED.value,
                "video_info": video_info,
                "frame_detections": frame_detections,
                "detection_summary": detection_summary,
            }

            # Update job with result
            job_data.set_result(result)

            logger.info(f"Job {job_id} completed successfully")

        except Exception as e:
            error_msg = f"Processing failed: {str(e)}"
            logger.error(f"Job {job_id} failed: {error_msg}", exc_info=True)
            job_data.set_error(error_msg)

    def _job_completed_callback(self, job_id: str, future: Future):
        """
        Callback when job future completes.

        Args:
            job_id: Job identifier
            future: Completed future
        """
        try:
            # Check if future raised an exception
            exception = future.exception()
            if exception:
                logger.error(f"Job {job_id} future raised exception: {exception}")
                with self._jobs_lock:
                    if job_id in self.jobs:
                        self.jobs[job_id].set_error(str(exception))
        except Exception as e:
            logger.error(f"Error in job completion callback: {e}")

    def cleanup_old_jobs(self, max_age_hours: int = None):
        """
        Clean up old completed jobs.

        Args:
            max_age_hours: Maximum age of jobs to keep (default: from settings)
        """
        max_age_hours = max_age_hours or settings.job_retention_hours
        cutoff_time = datetime.now() - timedelta(hours=max_age_hours)

        with self._jobs_lock:
            jobs_to_remove = []

            for job_id, job_data in self.jobs.items():
                if job_data.completed_at and job_data.completed_at < cutoff_time:
                    jobs_to_remove.append(job_id)

            for job_id in jobs_to_remove:
                # Clean up files if they exist
                job_data = self.jobs[job_id]
                if job_data.logo_path and job_data.logo_path.exists():
                    job_data.logo_path.unlink()
                if job_data.video_path and job_data.video_path.exists():
                    job_data.video_path.unlink()

                # Remove job
                del self.jobs[job_id]
                if job_id in self.futures:
                    del self.futures[job_id]

        if jobs_to_remove:
            logger.info(f"Cleaned up {len(jobs_to_remove)} old jobs")

    def get_stats(self) -> Dict:
        """
        Get job manager statistics.

        Returns:
            Statistics dictionary
        """
        with self._jobs_lock:
            total_jobs = len(self.jobs)
            pending = sum(1 for job in self.jobs.values() if job.status == JobStatus.PENDING)
            processing = sum(1 for job in self.jobs.values() if job.status == JobStatus.PROCESSING)
            completed = sum(1 for job in self.jobs.values() if job.status == JobStatus.COMPLETED)
            failed = sum(1 for job in self.jobs.values() if job.status == JobStatus.FAILED)

        return {
            "total_jobs": total_jobs,
            "pending": pending,
            "processing": processing,
            "completed": completed,
            "failed": failed,
            "max_workers": self.max_workers,
        }

    def shutdown(self, wait: bool = True):
        """
        Shutdown the job manager and thread pool.

        Args:
            wait: Whether to wait for running jobs to complete
        """
        logger.info(f"Shutting down JobManager (wait={wait})")
        self.executor.shutdown(wait=wait)


# Global job manager instance
job_manager = JobManager()
