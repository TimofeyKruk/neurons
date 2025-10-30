"""
Video processing module for logo detection.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
import logging

logger = logging.getLogger(__name__)

UPDATE_PROGRESS_INTERVAL = 10
MIN_MATCH_COUNT = 15
LOWE_RATIO = 0.7
MIN_NUM_FEATURES = 10


def initialize_detectors():
    # Initialize SIFT detector
    sift_detector = cv2.SIFT_create(
        nfeatures=4000,
        contrastThreshold=0.02,  # lowering value to achieve more small features
        edgeThreshold=5,  # lowering value to achieve fewer fake edge points
        sigma=1.6,
        enable_precise_upscale=True,
    )
    akaze_detector = cv2.AKAZE_create(
        descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
        threshold=0.0001,  # lowering value to achieve more features
    )
    return sift_detector, akaze_detector


def initialize_matchers():
    # Initialize FLANN matcher
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=128)
    flann_matcher = cv2.FlannBasedMatcher(index_params, search_params)
    # Initialize BFMatcher for AKAZE
    akaze_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    return flann_matcher, akaze_matcher


class VideoProcessor:
    """
    Video processor for detecting logos in video frames.
    """

    def __init__(self):
        """Initialize the video processor."""
        self.sift_detector, self.akaze_detector = initialize_detectors()
        self.flann_matcher, self.akaze_matcher = initialize_matchers()

    def process_video(
        self,
        logo_path: Path,
        video_path: Path,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Tuple[Dict[str, List[List[float]]], Dict[str, any]]:
        """
        Process video and detect logo in frames.

        Args:
            logo_path: Path to the logo image
            video_path: Path to the video file
            progress_callback: Optional callback for progress updates (current_frame, total_frames, message)

        Returns:
            Tuple of (frame_detections, video_info)
            - frame_detections: Dict mapping frame indices to bounding box coordinates
            - video_info: Dict containing video metadata
        """
        logger.info(f"Starting video processing: {video_path}")

        # Load logo image
        logo_image = cv2.imread(str(logo_path))
        if logo_image is None:
            raise ValueError(f"Failed to load logo image: {logo_path}")

        logo_image = cv2.GaussianBlur(logo_image, (3, 3), 0.5)
        # logo_image = cv2.bilateralFilter(logo_image, 5, 75, 75)

        logo_image = cv2.cvtColor(logo_image, cv2.COLOR_BGR2GRAY)

        # Open video with explicit FFmpeg backend for consistency
        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            # Fallback to default backend if FFmpeg fails
            logger.warning("FFmpeg backend failed, falling back to default backend")
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise ValueError(f"Failed to open video: {video_path}")

        # Log which backend is being used
        backend_name = cap.getBackendName()
        logger.info(f"Using OpenCV backend: {backend_name}")

        # Get video information
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_seconds = total_frames / fps if fps > 0 else 0

        video_info = {
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration_seconds": duration_seconds,
        }
        logger.info(f"Video info: {width}x{height}, {fps} fps, {total_frames} frames -- {video_path}")

        frame_detections = {}
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.GaussianBlur(frame, (3, 3), 0.5)
            # frame = cv2.bilateralFilter(frame, 5, 75, 75)

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Process the frame
            logger.debug(f"Processing frame {frame_idx}")
            # dst = self._detect_logo_in_frame(logo_image, gray_frame)
            dst = self._detect_logo_multiscale(logo_image, gray_frame)
            logger.debug(f"Frame {frame_idx} detection result: {dst}")

            if dst is not None:
                frame_detections[str(frame_idx)] = dst

            # Update progress
            if progress_callback and frame_idx % UPDATE_PROGRESS_INTERVAL == 0:
                message = f"Processing frame {frame_idx} of {total_frames}"
                progress_callback(frame_idx, total_frames, message)

            frame_idx += 1

        cap.release()

        # Final progress update
        if progress_callback:
            progress_callback(total_frames, total_frames, "Processing completed")
        logger.info(f"Video processing completed. Detections in {len(frame_detections)} frames")

        return frame_detections, video_info

    def _detect_logo_in_frame(self, logo_image: np.ndarray, frame: np.ndarray) -> Optional[list]:
        """
        Detect logo in a single frame using feature matching.

        Args:
            logo_image: The logo image to detect
            frame: The video frame to search in

        Returns:
            Bounding polygon coordinates or None
        """
        # SIFT detection and matching
        kp1S, des1S = self.sift_detector.detectAndCompute(logo_image, None)
        kp2S, des2S = self.sift_detector.detectAndCompute(frame, None)

        # Check if descriptors were successfully computed
        if des1S is None or des2S is None:
            logger.debug("Failed to compute SIFT descriptors for logo or frame")
            return None
        logger.debug(f"SIFT features detected - logo: {len(kp1S)}, frame: {len(kp2S)}")
        logger.debug(f"SIFT descriptors - logo: {des1S.shape}, frame: {des2S.shape}")
        # Check if enough features were detected
        num_features_logo = des1S.shape[0]
        num_features_frame = des2S.shape[0]
        if num_features_logo < MIN_NUM_FEATURES or num_features_frame < MIN_NUM_FEATURES:
            logger.debug(f"Not enough SIFT features detected - logo: {num_features_logo}, frame: {num_features_frame}")
            return None

        # 2-NN both directions
        m12 = self.flann_matcher.knnMatch(des1S, des2S, k=2)
        m21 = self.flann_matcher.knnMatch(des2S, des1S, k=2)
        good12 = [m for m, n in m12 if m.distance < LOWE_RATIO * n.distance]
        good21 = [m for m, n in m21 if m.distance < LOWE_RATIO * n.distance]
        # Mutual-1NN filter (symmetric matching)
        rev = {m.queryIdx: (m.trainIdx, m.distance) for m in good21}
        goodS = []
        for m in good12:
            r = rev.get(m.trainIdx, None)
            if r is not None and r[0] == m.queryIdx:
                goodS.append(m)

        # AKAZE detection and matching
        kp1A, des1A = self.akaze_detector.detectAndCompute(logo_image, None)
        kp2A, des2A = self.akaze_detector.detectAndCompute(frame, None)

        # Check if descriptors were successfully computed
        if des1A is None or des2A is None:
            logger.debug("Failed to compute AKAZE descriptors for logo or frame")
            return None
        logger.debug(f"AKAZE features detected - logo: {len(kp1A)}, frame: {len(kp2A)}")
        logger.debug(f"AKAZE descriptors - logo: {des1A.shape}, frame: {des2A.shape}")

        # Check if enough features were detected
        num_features_logo = des1A.shape[0]
        num_features_frame = des2A.shape[0]
        if num_features_logo < MIN_NUM_FEATURES or num_features_frame < MIN_NUM_FEATURES:
            logger.debug(f"Not enough AKAZE features detected - logo: {num_features_logo}, frame: {num_features_frame}")
            return None

        matchesA = self.akaze_matcher.knnMatch(des1A, des2A, k=2)
        goodA = []
        if len(matchesA) != 0 and len(matchesA[0]) == 2:
            for m, n in matchesA:
                if m.distance < 0.7 * n.distance:
                    goodA.append(m)

        logger.debug(f"Good S matches: {len(goodS)}")
        logger.debug(f"Good A matches: {len(goodA)}")
        if len(goodS) + len(goodA) >= MIN_MATCH_COUNT:
            src_ptsS = np.float32([kp1S[m.queryIdx].pt for m in goodS]).reshape(-1, 1, 2)
            dst_ptsS = np.float32([kp2S[m.trainIdx].pt for m in goodS]).reshape(-1, 1, 2)

            src_ptsA = np.float32([kp1A[m.queryIdx].pt for m in goodA]).reshape(-1, 1, 2)
            dst_ptsA = np.float32([kp2A[m.trainIdx].pt for m in goodA]).reshape(-1, 1, 2)

            # Uniting AKAZE and SIFT features
            src_pts = np.concatenate((src_ptsS, src_ptsA), axis=0)
            dst_pts = np.concatenate((dst_ptsS, dst_ptsA), axis=0)

            M, _ = cv2.findHomography(src_pts, dst_pts, cv2.USAC_MAGSAC)

            h, w = logo_image.shape
            pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)

            if M is not None:
                dst = cv2.perspectiveTransform(pts, M)
                return np.int32(dst).reshape(-1, 2).tolist()
            else:
                return None
        else:
            logger.debug(f"Not enough matches are found - {len(goodS) + len(goodA)}/{MIN_MATCH_COUNT}")
            return None

    def _detect_logo_multiscale(
        self, logo_image: np.ndarray, frame: np.ndarray, scales: List[float] = [0.5, 1.0]
    ) -> Optional[list]:
        """
        Detect the logo in a video frame at multiple scales.

        Args:
            logo_image: The logo image to be detected.
            frame: The video frame in which to search for the logo.
            scales: List of scaling factors to apply to the frame for detection.

        Returns:
            Polygon coordinates of detected logo (as list of [x, y] points) if found,
            with coordinates mapped to original frame size, or None if not detected.
        """
        for scale in scales:
            if scale != 1.0:
                scaled_frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            else:
                scaled_frame = frame

            result = self._detect_logo_in_frame(logo_image, scaled_frame)
            if result is not None:
                logging.info(f"Logo detected at scale {scale}")
                # Scale coordinates back
                return [[int(round(x / scale)), int(round(y / scale))] for x, y in result]

        return None
