import cv2
import os
from pathlib import Path
import cv2 as cv
from feature_matching import FeatureMatching
import numpy as np


def process_video(logo_path, video_path):
    feature_matcher = FeatureMatching()

    logo_image = cv.imread(logo_path, cv.IMREAD_GRAYSCALE)

    if logo_image is None:
        print(f"Error: Could not load logo image from '{logo_path}'")
        return

    # Convert to Path object
    video_path = Path(video_path)

    # Check if video exists
    if not video_path.exists():
        print(f"Error: Video file '{video_path}' not found!")
        return

    # Create output folder with same name as video (without extension)
    output_folder = video_path.parent / video_path.stem
    output_folder.mkdir(exist_ok=True)

    # Open video
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Error: Cannot open video '{video_path}'")
        return

    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {video_path.name}")
    print(f"Total frames: {total_frames}")
    print(f"FPS: {fps}")
    print(f"Resolution: {width}x{height}")
    print(f"Output folder: {output_folder}")

    # Create video writer for output
    output_video_path = output_folder / f"{video_path.stem}_processed.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or 'XVID', 'H264'
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

    if not out.isOpened():
        print(f"Error: Cannot create output video '{output_video_path}'")
        cap.release()
        return

    print(f"Output video: {output_video_path}")
    print("Processing frames...\n")

    frame_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Process the frame
        dst = feature_matcher.run(logo_image, cv.cvtColor(frame, cv.COLOR_BGR2GRAY))
        if dst is not None:
            # print("DST: ", dst)
            result_frame = cv.polylines(frame, [np.int32(dst)], True, (20, 240, 50), 5, cv.LINE_AA)

            # Ensure correct size
            if result_frame.shape[:2] != (height, width):
                result_frame = cv.resize(result_frame, (width, height))

            # Write the processed frame to output video
            out.write(result_frame)
        else:
            # If processing failed, write original frame
            out.write(frame)

        frame_count += 1

        # Print progress every 100 frames
        if frame_count % 100 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {frame_count}/{total_frames} frames ({progress:.1f}%)")

    cap.release()
    out.release()

    print(f"\nComplete! Processed {frame_count} frames.")
    print(f"Output video saved to: {output_video_path}")


if __name__ == "__main__":
    logo_path = "/Users/timofey.kruk/ITRex/neurons/DATA/neurons_logo.jpg"

    # Process multiple videos
    video_paths = [
        "/Users/timofey.kruk/ITRex/neurons/DATA/Video_1.mp4",
        "/Users/timofey.kruk/ITRex/neurons/DATA/Video_2.mp4",
        "/Users/timofey.kruk/ITRex/neurons/DATA/Video_3.mp4",
        "/Users/timofey.kruk/ITRex/neurons/DATA/Video_4.mp4"
    ]

    for video_path in video_paths:
        if os.path.exists(video_path):
            print(f"\n{'=' * 60}")
            process_video(logo_path, video_path)
            print(f"{'=' * 60}\n")
        else:
            print(f"Skipping: {video_path} (not found)")

    print("All done!")
