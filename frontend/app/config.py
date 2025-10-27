"""
Configuration module for the Logo Detection Frontend Application.
Contains all configuration settings, API endpoints, and constants.
"""

import os
from dataclasses import dataclass
from typing import List


@dataclass
class APIConfig:
    """API configuration settings."""

    base_url: str = os.getenv("API_BASE_URL", "http://localhost:8000")

    timeout_upload: int = 30
    timeout_status: int = 5
    timeout_result: int = 30

    @property
    def health_endpoint(self) -> str:
        print(f"Health endpoint: {self.base_url}/health")
        return f"{self.base_url}/health"

    @property
    def process_endpoint(self) -> str:
        return f"{self.base_url}/api/v1/process"

    def status_endpoint(self, job_id: str) -> str:
        return f"{self.base_url}/api/v1/status/{job_id}"

    def result_endpoint(self, job_id: str) -> str:
        return f"{self.base_url}/api/v1/result/{job_id}"


@dataclass
class UIConfig:
    """UI configuration settings."""

    page_title: str = "Logo Detection Service"
    page_icon: str = "🔍"
    layout: str = "wide"

    # Supported file types
    logo_types: List[str] = None
    video_types: List[str] = None

    def __post_init__(self):
        if self.logo_types is None:
            self.logo_types = ["jpg", "jpeg", "png"]
        if self.video_types is None:
            self.video_types = ["mp4"]


@dataclass
class VideoConfig:
    """Video processing configuration."""

    # Bounding box visualization settings
    bbox_color: tuple = (20, 240, 50)  # BGR format: Green
    bbox_thickness: int = 3
    bbox_line_type: int = 16  # cv2.LINE_AA

    # Progress polling settings
    max_poll_attempts: int = 600  # 10 * 3 = 30 min
    poll_interval: float = 3.0  # seconds


class Config:
    """Main configuration class combining all settings."""

    def __init__(self):
        self.api = APIConfig()
        self.ui = UIConfig()
        self.video = VideoConfig()

    @property
    def custom_css(self) -> str:
        """Returns custom CSS for the application."""
        return """
        <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .status-box {
            padding: 1rem;
            border-radius: 0.5rem;
            margin: 1rem 0;
        }
        .status-processing {
            background-color: #fff3cd;
            border-left: 4px solid #ffc107;
        }
        .status-success {
            background-color: #d4edda;
            border-left: 4px solid #28a745;
        }
        .status-error {
            background-color: #f8d7da;
            border-left: 4px solid #dc3545;
        }
        .info-card {
            padding: 1rem;
            border-radius: 0.5rem;
            background-color: #f0f2f6;
            margin: 0.5rem 0;
        }
        </style>
        """


# Global configuration instance
config = Config()
