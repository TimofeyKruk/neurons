"""
UI Components module containing reusable Streamlit components.
Provides consistent UI elements across the application.
"""

import streamlit as st
from typing import Optional, Dict, Any
from io import BytesIO


class UIComponents:
    """Collection of reusable UI components for the application."""

    @staticmethod
    def render_header():
        """Render the main application header."""
        st.markdown(
            '<div class="main-header">Logo Detection Service</div>',
            unsafe_allow_html=True,
        )

    @staticmethod
    def render_sidebar_info():
        """Render the sidebar information section."""
        with st.sidebar:
            st.header("About")
            st.write("""
            This application detects logos in video files using computer vision.
            
            **How to use:**
            1. Upload a logo image (JPG/PNG)
            2. Upload a video file (MP4)
            3. Click 'Process Video'
            4. Wait for processing to complete
            5. Download the annotated video
            """)
            st.markdown("---")

    @staticmethod
    def render_api_status(is_healthy: bool, status_message: str):
        """
        Render the API status indicator in the sidebar.

        Args:
            is_healthy: Whether the API is healthy
            status_message: Status message to display
        """
        with st.sidebar:
            st.header("📊 API Status")
            if is_healthy:
                st.success(status_message)
            else:
                st.error(status_message)

    @staticmethod
    def render_file_uploaders():
        """
        Render file upload widgets for logo and video.

        Returns:
            Tuple of (logo_file, video_file)
        """
        st.subheader("📤 Upload Files")
        
        # Create two columns for logo and video upload
        col1, col2 = st.columns(2)

        with col1:
            # Logo upload
            logo_file = st.file_uploader(
                "Upload Logo Image",
                type=["jpg", "jpeg", "png"],
                help="Upload the logo you want to detect in the video",
            )

            if logo_file:
                st.image(logo_file, caption="Uploaded Logo", width=200)

        with col2:
            # Video upload
            video_file = st.file_uploader(
                "Upload Video File",
                type=["mp4"],
                help="Upload the video file to analyze",
            )

            if video_file:
                st.video(video_file)
                video_size_mb = len(video_file.getvalue()) / (1024 * 1024)
                st.info(f"📹 Video size: {video_size_mb:.2f} MB")

        return logo_file, video_file

    @staticmethod
    def render_status_box(
        status: str, progress: int, job_id: str, error: Optional[str] = None
    ):
        """
        Render a status box showing current processing state.

        Args:
            status: Current status (processing, completed, failed)
            progress: Progress percentage (0-100)
            job_id: Job identifier
            error: Error message if status is failed
        """
        if status == "processing":
            st.markdown(
                f'<div class="status-box status-processing">'
                f"⏳ <strong>Processing...</strong><br>"
                f"Progress: {progress}%<br>"
                f"Job ID: {job_id}"
                f"</div>",
                unsafe_allow_html=True,
            )
        elif status == "completed":
            st.markdown(
                f'<div class="status-box status-success">'
                f"✅ <strong>Processing Complete!</strong><br>"
                f"Job ID: {job_id}"
                f"</div>",
                unsafe_allow_html=True,
            )
        elif status == "failed":
            error_text = error or "Unknown error"
            st.markdown(
                f'<div class="status-box status-error">'
                f"❌ <strong>Processing Failed</strong><br>"
                f"Error: {error_text}"
                f"</div>",
                unsafe_allow_html=True,
            )

    @staticmethod
    def render_video_info(video_info: Dict[str, Any]):
        """
        Render video information card.

        Args:
            video_info: Dictionary containing video metadata
        """
        if "error" not in video_info:
            st.markdown(
                f'<div class="info-card">'
                f"📊 <strong>Video Information</strong><br>"
                f"Resolution: {video_info['width']}x{video_info['height']}<br>"
                f"FPS: {video_info['fps']:.2f}<br>"
                f"Total Frames: {video_info['total_frames']}<br>"
                f"Duration: {video_info['duration_seconds']:.2f}s"
                f"</div>",
                unsafe_allow_html=True,
            )

    @staticmethod
    def render_results(result_video_bytes: bytes, job_id: str):
        """
        Render the results section with processed video.

        Args:
            result_video_bytes: Processed video file content
            job_id: Job identifier
        """
        st.markdown("---")
        st.subheader("🎉 Results")

        col1, col2 = st.columns([2, 1])

        with col1:
            # Wrap bytes in BytesIO for proper video preview
            video_io = BytesIO(result_video_bytes)
            st.video(video_io)

        with col2:
            st.download_button(
                label="⬇️ Download Annotated Video",
                data=result_video_bytes,
                file_name=f"annotated_{job_id}.mp4",
                mime="video/mp4",
            )

            if st.button("🔄 Process Another Video"):
                # Reset session state
                st.session_state.job_id = None
                st.session_state.processing = False
                st.session_state.result_video = None
                st.session_state.frame_detections = None
                st.rerun()

    @staticmethod
    def render_detection_stats(frame_detections: Dict[str, Any]):
        """
        Render statistics about logo detections.

        Args:
            frame_detections: Dictionary of frame detections
        """
        total_frames = len(frame_detections)

        st.markdown(
            f'<div class="info-card">'
            f"📈 <strong>Detection Statistics</strong><br>"
            f"Frames with logo detected: {total_frames}<br>"
            f"</div>",
            unsafe_allow_html=True,
        )

    @staticmethod
    def render_footer():
        """Render the application footer."""
        st.markdown("---")
        st.markdown(
            "<div style='text-align: center; color: #666;'>"
            "Logo Detection Service | Built with Streamlit & FastAPI"
            "</div>",
            unsafe_allow_html=True,
        )
