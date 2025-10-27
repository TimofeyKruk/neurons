"""
API Client module for communicating with the backend service.
Handles all HTTP requests and responses.
"""

import requests
from typing import Dict, Any, Optional, Tuple

from .config import config


class APIClient:
    """Client for interacting with the Logo Detection Backend API."""

    def __init__(self):
        self.config = config.api

    def check_health(self) -> Tuple[bool, str]:
        """
        Check if the backend service is healthy.

        Returns:
            Tuple of (is_healthy, status_message)
        """
        try:
            response = requests.get(self.config.health_endpoint, timeout=2)
            if response.status_code == 200:
                return True, "✅ Backend Online"
            else:
                return False, f"❌ Backend Error ({response.status_code})"
        except requests.exceptions.ConnectionError:
            return False, "❌ Backend Offline (Connection Error)"
        except requests.exceptions.Timeout:
            return False, "❌ Backend Offline (Timeout)"
        except Exception as e:
            return False, f"❌ Backend Error: {str(e)}"

    def submit_job(self, logo_file: Any, video_file: Any) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Submit a processing job to the backend.

        Args:
            logo_file: Uploaded logo file object
            video_file: Uploaded video file object

        Returns:
            Tuple of (success, job_id, error_message)
        """
        try:
            files = {
                "logo": (logo_file.name, logo_file.getvalue(), logo_file.type),
                "video": (video_file.name, video_file.getvalue(), video_file.type),
            }

            response = requests.post(self.config.process_endpoint, files=files, timeout=self.config.timeout_upload)

            if response.status_code == 202:
                result = response.json()
                job_id = result.get("job_id")
                return True, job_id, None
            else:
                error_msg = response.json().get("detail", "Unknown error")
                return False, None, error_msg

        except requests.exceptions.ConnectionError:
            return False, None, "Cannot connect to backend service"
        except requests.exceptions.Timeout:
            return False, None, "Request timeout"
        except Exception as e:
            return False, None, str(e)

    def get_job_status(self, job_id: str) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """
        Get the status of a processing job.

        Args:
            job_id: The job identifier

        Returns:
            Tuple of (success, status_data, error_message)
            status_data contains: {'status': str, 'progress': int, 'error': str}
        """
        try:
            response = requests.get(self.config.status_endpoint(job_id), timeout=self.config.timeout_status)

            if response.status_code == 200:
                status_data = response.json()
                return True, status_data, None
            else:
                error_msg = f"Status check failed: {response.status_code}"
                return False, None, error_msg

        except Exception as e:
            return False, None, str(e)

    def get_result(self, job_id: str) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """
        Get the processing result from the backend.

        Args:
            job_id: The job identifier

        Returns:
            Tuple of (success, result_data, error_message)
            result_data contains: {
                'frame_detections': {
                    'frame_index': [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
                }
            }
        """
        try:
            response = requests.get(self.config.result_endpoint(job_id), timeout=self.config.timeout_result)

            if response.status_code == 200:
                result_data = response.json()
                return True, result_data, None
            else:
                error_msg = f"Failed to get result: {response.status_code}"
                return False, None, error_msg

        except Exception as e:
            return False, None, str(e)
