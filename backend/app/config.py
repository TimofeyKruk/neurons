"""
Configuration module for the backend service.
"""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # API Configuration
    api_title: str = "Logo Detection API"
    api_version: str = "1.0.0"
    api_description: str = "Backend service for detecting logos in videos"

    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = True

    # Worker Configuration
    max_workers: int = 5  # Number of concurrent video processing workers

    # File Upload Configuration
    max_upload_size: int = 500 * 1024 * 1024  # 500 MB
    allowed_video_extensions: list = [".mp4", ".avi", ".mov", ".mkv"]
    allowed_image_extensions: list = [".jpg", ".jpeg", ".png"]

    # Storage Configuration
    temp_dir: Path = Path("temp")


    # Job Configuration
    job_retention_hours: int = 24  # How long to keep job data
    progress_update_interval: int = 10  # Update progress every N frames

    # CORS Configuration
    allow_origins: list = ["*"]
    allow_credentials: bool = True
    allow_methods: list = ["*"]
    allow_headers: list = ["*"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.temp_dir.mkdir(exist_ok=True)


# Global settings instance
settings = Settings()
