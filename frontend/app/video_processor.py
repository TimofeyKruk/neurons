"""
Video Processing module for applying logo detection bounding boxes.
Handles video reading, frame processing, and video writing.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import tempfile
from pathlib import Path

from .config import config


class VideoProcessor:
    """Handles video processing and bounding box visualization."""

    def __init__(self):
        self.config = config.video

    def save_uploaded_video(self, video_bytes: bytes, original_filename: str = None) -> str:
        """
        Save uploaded video to a temporary file.

        Args:
            video_bytes: Video file content in bytes
            original_filename: Original filename to preserve extension

        Returns:
            Path to the temporary video file
        """
        # Preserve original file extension if available
        suffix = ".mp4"  # default
        if original_filename:
            ext = Path(original_filename).suffix
            if ext:
                suffix = ext

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file.write(video_bytes)
        temp_file.close()
        return temp_file.name

    def process_video_with_detections(
        self, video_path: str, frame_detections: Dict[str, List[List[float]]]
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Process video by drawing bounding boxes on frames with detections.

        Args:
            video_path: Path to the input video file
            frame_detections: Dictionary mapping frame indices to polygon coordinates
                             Format: {'0': [[x1, y1], [x2, y2], [x3, y3], [x4, y4]], ...}

        Returns:
            Tuple of (output_video_path, error_message)
        """
        cap = None
        out = None
        output_path = None

        try:
            # Open video with explicit FFmpeg backend for consistency
            cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)

            if not cap.isOpened():
                # Fallback to default backend if FFmpeg fails
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    return None, f"Cannot open video file: {video_path}"

            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Create output video file
            output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            output_path = output_file.name
            output_file.close()

            # Video writer with H264 codec for better compatibility
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            if not out.isOpened():
                return None, "Cannot create output video writer"

            # Process frames
            frame_idx = 0

            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                # Check if this frame has detections
                frame_key = str(frame_idx)
                if frame_key in frame_detections:
                    polylines = frame_detections[frame_key]

                    # Draw bounding box(es) on the frame
                    for polyline in polylines if isinstance(polylines[0][0], list) else [polylines]:
                        # Convert to numpy array and ensure integer coordinates
                        points = np.array(polyline, dtype=np.int32).reshape((-1, 1, 2))

                        # Draw the polyline (bounding box)
                        cv2.polylines(
                            frame,
                            [points],
                            isClosed=True,
                            color=self.config.bbox_color,
                            thickness=self.config.bbox_thickness,
                            lineType=cv2.LINE_AA,
                        )

                # Write frame to output
                out.write(frame)
                frame_idx += 1

            return output_path, None

        except Exception as e:
            return None, f"Error processing video: {str(e)}"

        finally:
            if cap is not None:
                cap.release()
            if out is not None:
                out.release()

    def get_video_info(self, video_bytes: bytes, original_filename: str = None) -> Dict[str, any]:
        """
        Extract information from video file.

        Args:
            video_bytes: Video file content in bytes
            original_filename: Original filename to preserve extension

        Returns:
            Dictionary with video information
        """
        temp_path = self.save_uploaded_video(video_bytes, original_filename)

        try:
            # Open video with explicit FFmpeg backend for consistency
            cap = cv2.VideoCapture(temp_path, cv2.CAP_FFMPEG)

            if not cap.isOpened():
                # Fallback to default backend if FFmpeg fails
                cap = cv2.VideoCapture(temp_path)
                if not cap.isOpened():
                    return {"error": "Cannot open video file"}

            info = {
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "duration_seconds": cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS),
            }

            cap.release()
            return info

        except Exception as e:
            return {"error": str(e)}
        finally:
            # Clean up temp file
            Path(temp_path).unlink(missing_ok=True)

    @staticmethod
    def cleanup_temp_file(file_path: str):
        """
        Clean up temporary file.

        Args:
            file_path: Path to the file to delete
        """
        try:
            Path(file_path).unlink(missing_ok=True)
        except Exception:
            pass
