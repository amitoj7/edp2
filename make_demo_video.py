"""Build a short MP4 demo video from downloaded dataset sample images."""

from pathlib import Path
from typing import List

import cv2
import numpy as np

from config import get_config
from utils import ensure_dir


def list_frames(image_dir: Path) -> List[Path]:
    """Return sorted sample image paths for video generation.

    Args:
        image_dir: Directory containing sample images.

    Returns:
        List[Path]: Sorted image paths.
    """
    return sorted([path for path in image_dir.glob("*.jpg") if path.is_file()])


def add_caption(frame: np.ndarray, text: str) -> np.ndarray:
    """Add a simple caption strip to a frame.

    Args:
        frame: Source BGR frame.
        text: Caption text.

    Returns:
        np.ndarray: Captioned frame.
    """
    output = frame.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(output, text, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    return output


def main() -> None:
    """Create a short MP4 loop from sample dataset frames."""
    config = get_config()
    ensure_dir(config.demo.assets_dir)
    frames = list_frames(config.demo.sample_images_dir)
    if not frames:
        raise FileNotFoundError("No sample images found in %s" % config.demo.sample_images_dir)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(config.demo.demo_video_path),
        fourcc,
        float(config.demo.output_fps),
        (config.demo.target_video_width, config.demo.target_video_height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not open demo video writer")
    written_frames = 0
    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            resized = cv2.resize(
                frame,
                (config.demo.target_video_width, config.demo.target_video_height),
                interpolation=cv2.INTER_AREA,
            )
            captioned = add_caption(resized, "Dataset demo frame: %s" % frame_path.name)
            for _ in range(12):
                writer.write(captioned)
                written_frames += 1
    finally:
        writer.release()
    if written_frames == 0:
        raise RuntimeError("Demo video was not created because none of the sample images were readable")


if __name__ == "__main__":
    main()
