"""
Utility functions module providing helper functions for the application.
"""

from typing import Optional, Tuple, Dict, Any
import streamlit as st


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'job_id' not in st.session_state:
        st.session_state.job_id = None
    if 'processing' not in st.session_state:
        st.session_state.processing = False
    if 'result_video' not in st.session_state:
        st.session_state.result_video = None
    if 'frame_detections' not in st.session_state:
        st.session_state.frame_detections = None
    if 'video_path' not in st.session_state:
        st.session_state.video_path = None


def reset_session_state():
    """Reset session state to initial values."""
    st.session_state.job_id = None
    st.session_state.processing = False
    st.session_state.result_video = None
    st.session_state.frame_detections = None
    st.session_state.video_path = None


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in bytes to human-readable format.
    
    Args:
        size_bytes: File size in bytes
    
    Returns:
        Formatted string (e.g., "1.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def validate_files(logo_file, video_file) -> Tuple[bool, Optional[str]]:
    """
    Validate uploaded files.
    
    Args:
        logo_file: Uploaded logo file
        video_file: Uploaded video file
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not logo_file:
        return False, "Please upload a logo image"
    
    if not video_file:
        return False, "Please upload a video file"
    
    # Check file sizes (optional, adjust limits as needed)
    max_logo_size = 10 * 1024 * 1024  # 10 MB
    max_video_size = 500 * 1024 * 1024  # 500 MB
    
    logo_size = len(logo_file.getvalue())
    video_size = len(video_file.getvalue())
    
    if logo_size > max_logo_size:
        return False, f"Logo file too large ({format_file_size(logo_size)}). Maximum: 10 MB"
    
    if video_size > max_video_size:
        return False, f"Video file too large ({format_file_size(video_size)}). Maximum: 500 MB"
    
    return True, None


def parse_frame_detections(result_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Parse frame detections from API result data.
    
    Args:
        result_data: Result data from API
    
    Returns:
        Dictionary of frame detections or None if not available
    """
    # Handle both old API (video bytes) and new API (JSON with detections)
    if 'video_bytes' in result_data:
        # Old API: video is already processed by backend
        return None
    
    if 'frame_detections' in result_data:
        # New API: frame detections provided as JSON
        return result_data['frame_detections']
    
    if 'detections' in result_data:
        # Alternative format
        return result_data['detections']
    
    return None


def show_error_message(message: str):
    """
    Display an error message to the user.
    
    Args:
        message: Error message to display
    """
    st.error(f"⚠️ {message}")


def show_success_message(message: str):
    """
    Display a success message to the user.
    
    Args:
        message: Success message to display
    """
    st.success(f"✅ {message}")


def show_info_message(message: str):
    """
    Display an info message to the user.
    
    Args:
        message: Info message to display
    """
    st.info(f"ℹ️ {message}")



