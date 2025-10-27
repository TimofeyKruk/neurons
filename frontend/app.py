"""
Main application file for the Logo Detection Frontend.

This is the entry point for the Streamlit application. It uses modular components
from the app package to provide a clean, maintainable interface for logo detection in videos.
"""

import streamlit as st
import time

from app import (
    config,
    APIClient,
    VideoProcessor,
    UIComponents,
    initialize_session_state,
    validate_files,
    parse_frame_detections,
    show_error_message,
    show_success_message,
    show_info_message,
)


def main():
    """Main application entry point."""

    # Configure Streamlit page
    st.set_page_config(page_title=config.ui.page_title, page_icon=config.ui.page_icon, layout=config.ui.layout)

    # Apply custom CSS
    st.markdown(config.custom_css, unsafe_allow_html=True)

    # Initialize session state
    initialize_session_state()

    # Initialize components
    api_client = APIClient()
    video_processor = VideoProcessor()
    ui = UIComponents()

    # Render header
    ui.render_header()

    # Render sidebar
    ui.render_sidebar_info()

    # Check API health and render status
    is_healthy, status_msg = api_client.check_health()
    ui.render_api_status(is_healthy, status_msg)

    # Main content: File uploaders
    logo_file, video_file = ui.render_file_uploaders()

    # Processing section - new row below file uploaders
    st.markdown("---")
    st.subheader("⚙️ Processing")

    # Process button
    if st.button("🚀 Process Video", type="primary", disabled=st.session_state.processing):
        # Validate files
        is_valid, error_msg = validate_files(logo_file, video_file)

        if not is_valid:
            show_error_message(error_msg)
        else:
            with st.spinner("Uploading files and starting processing..."):
                # Submit job to backend
                success, job_id, error = api_client.submit_job(logo_file, video_file)

                if success:
                    st.session_state.job_id = job_id
                    st.session_state.processing = True
                    st.session_state.result_video = None
                    st.session_state.frame_detections = None

                    # Save original video for later processing
                    st.session_state.video_path = video_processor.save_uploaded_video(
                        video_file.getvalue(), video_file.name
                    )

                    show_success_message(f"Job submitted! Job ID: {job_id}")
                    st.rerun()
                else:
                    show_error_message(f"Failed to submit job: {error}")

    # Status monitoring section
    if st.session_state.processing and st.session_state.job_id:
        st.markdown("---")
        st.subheader("📊 Processing Status")

        status_placeholder = st.empty()
        progress_bar = st.progress(0)

        # Poll for status
        attempt = 0

        while st.session_state.processing and attempt < config.video.max_poll_attempts:
            success, status_data, error = api_client.get_job_status(st.session_state.job_id)

            if not success:
                show_error_message(f"Error checking status: {error}")
                st.session_state.processing = False
                break

            status = status_data.get("status")
            progress = status_data.get("progress", 0)

            # Update progress bar
            progress_bar.progress(progress / 100)

            if status == "processing":
                with status_placeholder:
                    ui.render_status_box("processing", progress, st.session_state.job_id)
                time.sleep(config.video.poll_interval)
                attempt += 1

            elif status == "completed":
                with status_placeholder:
                    ui.render_status_box("completed", 100, st.session_state.job_id)

                # Get result from backend
                with st.spinner("Retrieving results..."):
                    success, result_data, error = api_client.get_result(st.session_state.job_id)

                    if success:
                        frame_detections = parse_frame_detections(result_data)

                        if frame_detections:
                            with st.spinner(f"Drawing bounding boxes on {len(frame_detections)} frames..."):
                                show_info_message("Processing video with detections...")
                                output_path, error = video_processor.process_video_with_detections(
                                    st.session_state.video_path, frame_detections
                                )

                            if output_path:
                                # Read processed video
                                with open(output_path, "rb") as f:
                                    st.session_state.result_video = f.read()

                                # Clean up temp file
                                video_processor.cleanup_temp_file(output_path)

                                st.session_state.frame_detections = frame_detections
                                show_success_message("Video processed successfully!")
                            else:
                                show_error_message(f"Failed to process video: {error}")
                        else:
                            # Old API: Video already processed by backend
                            st.session_state.result_video = result_data.get("video_bytes")
                            show_success_message("Video retrieved successfully!")

                        st.session_state.processing = False

                        # Clean up temp video file
                        if st.session_state.video_path:
                            video_processor.cleanup_temp_file(st.session_state.video_path)

                        st.rerun()
                    else:
                        show_error_message(f"Failed to get result: {error}")
                        st.session_state.processing = False
                break

            elif status == "failed":
                error_msg = status_data.get("error", "Unknown error")
                with status_placeholder:
                    ui.render_status_box("failed", 0, st.session_state.job_id, error_msg)
                st.session_state.processing = False
                break

        if attempt >= config.video.max_poll_attempts:
            show_error_message("Processing timeout. Please check the backend logs.")
            st.session_state.processing = False

    # Results section
    if st.session_state.result_video and not st.session_state.processing:
        # Show detection statistics if available
        if st.session_state.frame_detections:
            ui.render_detection_stats(st.session_state.frame_detections)

        # Render results
        ui.render_results(st.session_state.result_video, st.session_state.job_id)

    # Footer
    ui.render_footer()


if __name__ == "__main__":
    main()
