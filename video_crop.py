import cv2
import os
from pathlib import Path


def extract_frames(video_path, frame_interval=0):
    """
    Extract every Nth frame from a video and save to a folder.

    Args:
        video_path: Path to the video file
        frame_interval: Extract every Nth frame (default: 50)
    """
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

    print(f"Video: {video_path.name}")
    print(f"Total frames: {total_frames}")
    print(f"FPS: {fps}")
    print(f"Output folder: {output_folder}")
    print(f"Extracting every {frame_interval}th frame...\n")

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Save every Nth frame
        if frame_count <40:
            output_path = output_folder / f"frame_{frame_count:06d}.jpg"
            cv2.imwrite(str(output_path), frame)
            saved_count += 1
            print(f"Saved: {output_path.name}")
        else:
            break

        frame_count += 1

    cap.release()

    print(f"\nComplete! Extracted {saved_count} frames from {frame_count} total frames.")
    print(f"Frames saved to: {output_folder}")


if __name__ == "__main__":
    print("Started")
    # Example usage
    video_path = "/Users/timofey.kruk/ITRex/neurons/DATA/Video_1.mp4"
    # video_path = "/Users/timofey.kruk/ITRex/neurons/DATA/Video_2.mp4"
    # video_path = "/Users/timofey.kruk/ITRex/neurons/DATA/Video_3.mp4"
    # video_path = "/Users/timofey.kruk/ITRex/neurons/DATA/Video_4.mp4"
    extract_frames(video_path)
    print("done")