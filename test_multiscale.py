import numpy as np
import cv2 as cv
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class LogoCandidate:
    """Represents a potential logo location"""
    x: int
    y: int
    w: int
    h: int
    score: float
    method: str  # 'sift' or 'template'
    num_matches: int = 0

    def get_center(self):
        return (self.x + self.w // 2, self.y + self.h // 2)


class SIFTFirstLogoDetector:
    """
    Uses SIFT matching to find candidate regions, then verifies with
    geometric constraints and optionally template matching.
    """

    def __init__(
            self,
            logo_img: np.ndarray,
            sift_min_matches: int = 8,
            sift_ratio_threshold: float = 0.75,
            min_inlier_ratio: float = 0.30,
            cluster_distance: int = 100,
            enable_template_verification: bool = True
    ):
        """
        Initialize the detector with a reference logo image.

        Args:
            logo_img: Grayscale logo image
            sift_min_matches: Minimum SIFT matches to consider a region
            sift_ratio_threshold: Lowe's ratio test threshold
            min_inlier_ratio: Minimum RANSAC inlier ratio
            cluster_distance: Distance threshold for clustering keypoints
            enable_template_verification: Whether to verify with template matching
        """
        self.logo_gray = logo_img
        self.sift_min_matches = sift_min_matches
        self.sift_ratio_threshold = sift_ratio_threshold
        self.min_inlier_ratio = min_inlier_ratio
        self.cluster_distance = cluster_distance
        self.enable_template_verification = enable_template_verification

        # Initialize SIFT with more permissive parameters
        self.sift = cv.SIFT_create(
            nfeatures=5000,  # More features
            contrastThreshold=0.015,  # Lower = more features (was 0.04 default)
            edgeThreshold=8,  # Higher = more edge features (was 10 default)
            sigma=1.6,
            enable_precise_upscale=True
        )

        # Precompute logo keypoints and descriptors
        self.logo_kp, self.logo_des = self.sift.detectAndCompute(self.logo_gray, None)

        # Initialize FLANN matcher
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=100)  # More checks for better matching
        self.flann = cv.FlannBasedMatcher(index_params, search_params)

        print(f"Logo initialized: {self.logo_gray.shape}, {len(self.logo_kp)} keypoints")

    def find_candidate_regions_with_sift(
            self,
            frame: np.ndarray
    ) -> List[LogoCandidate]:
        """
        Find candidate regions by clustering SIFT matches.

        Strategy:
        1. Match SIFT features across entire frame
        2. Cluster matched keypoints spatially
        3. For each cluster, estimate bounding box
        4. Verify with homography
        """
        # Detect keypoints in full frame
        frame_kp, frame_des = self.sift.detectAndCompute(frame, None)

        if frame_des is None or len(frame_kp) < self.sift_min_matches:
            print(f"Not enough frame keypoints: {len(frame_kp) if frame_kp else 0}")
            return []

        print(f"Frame keypoints: {len(frame_kp)}")

        # Match with logo
        try:
            matches = self.flann.knnMatch(self.logo_des, frame_des, k=2)
        except cv.error as e:
            print(f"Matching error: {e}")
            return []

        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.sift_ratio_threshold * n.distance:
                    good_matches.append(m)

        print(f"Good matches after ratio test: {len(good_matches)}")

        if len(good_matches) < self.sift_min_matches:
            print(f"Not enough matches: {len(good_matches)}/{self.sift_min_matches}")
            return []

        # Extract matched keypoint locations in frame
        matched_points = np.array([frame_kp[m.trainIdx].pt for m in good_matches])

        # Cluster matched points spatially
        clusters = self._cluster_points(matched_points, good_matches, frame_kp)

        print(f"Found {len(clusters)} spatial clusters")

        # Convert clusters to candidate regions
        candidates = []
        for cluster_idx, cluster_data in clusters.items():
            candidate = self._cluster_to_candidate(
                cluster_data,
                frame,
                self.logo_gray.shape
            )
            if candidate:
                candidates.append(candidate)

        return candidates

    def _cluster_points(
            self,
            points: np.ndarray,
            matches: List,
            frame_kp: List
    ) -> Dict[int, Dict]:
        """
        Cluster matched keypoints using simple distance-based clustering.
        Returns dict of cluster_id -> {points, matches, logo_points}
        """
        if len(points) == 0:
            return {}

        clusters = {}
        cluster_id = 0
        assigned = np.zeros(len(points), dtype=bool)

        for i in range(len(points)):
            if assigned[i]:
                continue

            # Find all points within cluster_distance
            distances = np.linalg.norm(points - points[i], axis=1)
            cluster_mask = distances < self.cluster_distance

            cluster_indices = np.where(cluster_mask)[0]

            if len(cluster_indices) >= self.sift_min_matches:
                # Create cluster
                clusters[cluster_id] = {
                    'frame_points': points[cluster_indices],
                    'matches': [matches[idx] for idx in cluster_indices],
                    'logo_points': np.array([self.logo_kp[matches[idx].queryIdx].pt
                                             for idx in cluster_indices])
                }
                cluster_id += 1
                assigned[cluster_indices] = True

        return clusters

    def _cluster_to_candidate(
            self,
            cluster_data: Dict,
            frame: np.ndarray,
            logo_shape: tuple
    ) -> Optional[LogoCandidate]:
        """
        Convert a cluster of matches to a candidate region with homography verification.
        """
        logo_pts = cluster_data['logo_points'].reshape(-1, 1, 2).astype(np.float32)
        frame_pts = cluster_data['frame_points'].reshape(-1, 1, 2).astype(np.float32)

        num_matches = len(logo_pts)

        if num_matches < self.sift_min_matches:
            return None

        # Compute homography
        try:
            M, mask = cv.findHomography(
                logo_pts,
                frame_pts,
                cv.USAC_MAGSAC,
                ransacReprojThreshold=5.0,
                maxIters=2000,
                confidence=0.995
            )
        except cv.error:
            return None

        if M is None:
            return None

        # Check inlier ratio
        inlier_count = np.sum(mask)
        inlier_ratio = inlier_count / num_matches

        if inlier_ratio < self.min_inlier_ratio:
            return None

        # Transform logo corners to frame
        h_logo, w_logo = logo_shape
        logo_corners = np.float32([[0, 0], [0, h_logo - 1], [w_logo - 1, h_logo - 1], [w_logo - 1, 0]]).reshape(-1, 1,
                                                                                                                2)

        try:
            frame_corners = cv.perspectiveTransform(logo_corners, M)
        except cv.error:
            return None

        # Validate homography
        if not self._validate_homography(M, logo_shape, frame.shape, frame_corners):
            return None

        # Calculate bounding box
        x_coords = frame_corners[:, 0, 0]
        y_coords = frame_corners[:, 0, 1]

        x_min, x_max = int(np.min(x_coords)), int(np.max(x_coords))
        y_min, y_max = int(np.min(y_coords)), int(np.max(y_coords))

        w = x_max - x_min
        h = y_max - y_min

        # Store the actual corners for drawing
        score = inlier_ratio * (inlier_count / num_matches)

        candidate = LogoCandidate(
            x=x_min,
            y=y_min,
            w=w,
            h=h,
            score=score,
            method='sift',
            num_matches=inlier_count
        )
        candidate.corners = frame_corners  # Store for precise drawing

        print(f"  ✓ Candidate: {num_matches} matches, {inlier_ratio:.1%} inliers, score={score:.3f}")

        return candidate

    def _validate_homography(
            self,
            M: np.ndarray,
            logo_shape: tuple,
            frame_shape: tuple,
            transformed_corners: np.ndarray,
            min_area_ratio: float = 0.03,
            max_area_ratio: float = 20.0,
            max_skew: float = 0.5
    ) -> bool:
        """Validate that homography represents a plausible transformation"""
        h_logo, w_logo = logo_shape
        h_frame, w_frame = frame_shape

        # Check if all points are within frame (with small margin)
        margin = 10
        if (np.any(transformed_corners < -margin) or
                np.any(transformed_corners[:, 0, 0] >= w_frame + margin) or
                np.any(transformed_corners[:, 0, 1] >= h_frame + margin)):
            return False

        # Calculate area ratio
        logo_area = h_logo * w_logo
        detected_area = cv.contourArea(transformed_corners)

        if detected_area <= 0:
            return False

        area_ratio = detected_area / logo_area

        if not (min_area_ratio < area_ratio < max_area_ratio):
            return False

        # Check aspect ratio preservation (more lenient)
        detected_h = np.linalg.norm(transformed_corners[1] - transformed_corners[0])
        detected_w = np.linalg.norm(transformed_corners[2] - transformed_corners[1])

        if detected_h == 0 or detected_w == 0:
            return False

        aspect_ratio = (detected_h / detected_w) / (h_logo / w_logo)

        if not (0.3 < aspect_ratio < 3.0):  # More lenient
            return False

        return True

    def verify_with_template_matching(
            self,
            frame: np.ndarray,
            candidate: LogoCandidate
    ) -> bool:
        """
        Optionally verify a SIFT candidate with template matching.
        """
        # Extract ROI with small margin
        margin = 20
        x1 = max(0, candidate.x - margin)
        y1 = max(0, candidate.y - margin)
        x2 = min(frame.shape[1], candidate.x + candidate.w + margin)
        y2 = min(frame.shape[0], candidate.y + candidate.h + margin)

        roi = frame[y1:y2, x1:x2]

        if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 10:
            return True  # Skip verification if ROI is too small

        # Resize logo to match candidate size
        resized_logo = cv.resize(self.logo_gray, (candidate.w, candidate.h))

        # Try template matching
        if resized_logo.shape[0] > roi.shape[0] or resized_logo.shape[1] > roi.shape[1]:
            return True  # Skip if logo is larger than ROI

        result = cv.matchTemplate(roi, resized_logo, cv.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv.minMaxLoc(result)

        threshold = 0.4  # Lower threshold for verification
        return max_val >= threshold

    def merge_overlapping_candidates(
            self,
            candidates: List[LogoCandidate],
            overlap_threshold: float = 0.3
    ) -> List[LogoCandidate]:
        """Merge overlapping candidates, keeping the one with higher score"""
        if not candidates:
            return []

        candidates = sorted(candidates, key=lambda c: c.score, reverse=True)
        merged = []

        for candidate in candidates:
            should_add = True
            for existing in merged:
                iou = self._calculate_iou(candidate, existing)
                if iou > overlap_threshold:
                    should_add = False
                    break

            if should_add:
                merged.append(candidate)

        return merged

    def _calculate_iou(self, box1: LogoCandidate, box2: LogoCandidate) -> float:
        """Calculate Intersection over Union between two boxes"""
        x1_min, y1_min = box1.x, box1.y
        x1_max, y1_max = box1.x + box1.w, box1.y + box1.h

        x2_min, y2_min = box2.x, box2.y
        x2_max, y2_max = box2.x + box2.w, box2.y + box2.h

        x_inter_min = max(x1_min, x2_min)
        y_inter_min = max(y1_min, y2_min)
        x_inter_max = min(x1_max, x2_max)
        y_inter_max = min(y1_max, y2_max)

        if x_inter_max <= x_inter_min or y_inter_max <= y_inter_min:
            return 0.0

        inter_area = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)
        box1_area = box1.w * box1.h
        box2_area = box2.w * box2.h
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    def detect(self, frame: np.ndarray) -> List[np.ndarray]:
        """
        Main detection pipeline: SIFT clustering + verification.

        Returns:
            List of bounding boxes (4 corner points) for detected logos
        """
        # Step 1: Find candidates with SIFT clustering
        candidates = self.find_candidate_regions_with_sift(frame)

        if not candidates:
            print("No candidates found")
            return []

        print(f"Found {len(candidates)} SIFT candidates")

        # Step 2: Optional template matching verification
        if self.enable_template_verification:
            verified = []
            for i, candidate in enumerate(candidates):
                print(f"Verifying candidate {i + 1}/{len(candidates)} with template matching...")
                if self.verify_with_template_matching(frame, candidate):
                    verified.append(candidate)
                    print("  ✓ Passed template verification")
                else:
                    print("  ✗ Failed template verification")
            candidates = verified

        # Step 3: Merge overlapping detections
        candidates = self.merge_overlapping_candidates(candidates, overlap_threshold=0.3)

        print(f"Final detections: {len(candidates)}")

        # Return corner points for drawing
        boxes = []
        for candidate in candidates:
            if hasattr(candidate, 'corners'):
                boxes.append(candidate.corners)

        return boxes


def visualize_detections(frame: np.ndarray, boxes: List[np.ndarray],
                         candidates: List[LogoCandidate] = None) -> np.ndarray:
    """Draw bounding boxes and candidate info on frame"""
    vis_frame = frame.copy()
    if len(vis_frame.shape) == 2:
        vis_frame = cv.cvtColor(vis_frame, cv.COLOR_GRAY2BGR)

    # Draw final detections in green
    for box in boxes:
        cv.polylines(vis_frame, [np.int32(box)], True, (0, 255, 0), 3, cv.LINE_AA)

    # Optionally draw all candidates in yellow (for debugging)
    if candidates:
        for candidate in candidates:
            if hasattr(candidate, 'corners'):
                cv.polylines(vis_frame, [np.int32(candidate.corners)], True, (0, 255, 255), 2, cv.LINE_AA)
                # Add text with match info
                text = f"{candidate.num_matches}m"
                cv.putText(vis_frame, text, (candidate.x, candidate.y - 5),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    return vis_frame


# Example usage
if __name__ == "__main__":
    # Load logo and frame
    logo = cv.imread('DATA/neurons_logo.jpg', cv.IMREAD_GRAYSCALE)

    img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000025.jpg", cv.IMREAD_GRAYSCALE)
    img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000000.jpg", cv.IMREAD_GRAYSCALE)
    # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_1/frame_000012.jpg", cv.IMREAD_GRAYSCALE)
    # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_4/frame_000050.jpg", cv.IMREAD_GRAYSCALE)
    # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_4/frame_000150.jpg", cv.IMREAD_GRAYSCALE)
    # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_3/frame_000350.jpg", cv.IMREAD_GRAYSCALE)
    # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_2/frame_000100.jpg", cv.IMREAD_GRAYSCALE)  # Hard
    # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/Video_2/frame_000r175.jpg", cv.IMREAD_GRAYSCALE)  # Hard
    # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/screenshot_neurons.jpg", cv.IMREAD_GRAYSCALE)  # Hard
    # img2 = cv.imread("/Users/timofey.kruk/ITRex/neurons/DATA/screenshot_neuronsR.jpg", cv.IMREAD_GRAYSCALE)  # Hard

    # Initialize detector
    detector = SIFTFirstLogoDetector(
        logo,
        sift_min_matches=5,  # Lower threshold
        sift_ratio_threshold=0.8,  # Lowe's ratio
        min_inlier_ratio=0.30,  # Minimum inlier ratio
        cluster_distance=100,  # Cluster keypoints within 100px
        enable_template_verification=True  # Enable template matching verification
    )

    # Detect logos
    boxes = detector.detect(img2)

    # Visualize
    vis_frame = visualize_detections(img2, boxes)

    cv.imshow('Detections', vis_frame)
    cv.waitKey(0)
    cv.destroyAllWindows()