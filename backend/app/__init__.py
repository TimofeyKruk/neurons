"""
Logo Detection Backend Application

A FastAPI-based service for detecting logos in videos using
concurrent processing with ThreadPoolExecutor.
"""

__version__ = "1.0.0"
__author__ = "AI Engineer"
__description__ = "Backend API for logo detection in videos"

# Import key components for convenient access
from app.main import app
from app.config import settings
from app.job_manager import job_manager, JobManager, JobData
from app.models import (
    JobStatus,
    HealthResponse,
    JobSubmitResponse,
    JobStatusResponse,
    JobResultResponse,
)

# Define what's available when doing: from app import *
__all__ = [
    "app",
    "settings",
    "job_manager",
    "JobManager",
    "JobData",
    "JobStatus",
    "HealthResponse",
    "JobSubmitResponse",
    "JobStatusResponse",
    "JobResultResponse",
]