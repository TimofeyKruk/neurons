"""
Logo Detection Frontend Application Package.

This package provides a modular frontend for the logo detection service.
"""

from .config import config
from .api_client import APIClient
from .video_processor import VideoProcessor
from .ui_components import UIComponents
from .utils import (
    initialize_session_state,
    reset_session_state,
    validate_files,
    parse_frame_detections,
    show_error_message,
    show_success_message,
    show_info_message
)

__all__ = [
    'config',
    'APIClient',
    'VideoProcessor',
    'UIComponents',
    'initialize_session_state',
    'reset_session_state',
    'validate_files',
    'parse_frame_detections',
    'show_error_message',
    'show_success_message',
    'show_info_message'
]

__version__ = '1.0.0'



