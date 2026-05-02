"""Shared helpers for ANPR detection, timing, resizing, and safe loading."""

import gc
import logging
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Deque, Generator, List, Optional, Tuple

import cv2
import numpy as np

def ensure_dir(path: Path) -> None:
    """Create a directory and parents if they do not already exist.

    Args:
        path: Directory path to create.

    Raises:
        OSError: If the directory cannot be created.
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logging.getLogger(__name__).error("Could not create directory %s: %s", path, exc)
        raise


def crop_plate(frame: np.ndarray, box: Tuple[int, int, int, int], padding: int = 10) -> np.ndarray:
    """Crop a plate region from a frame with boundary-safe padding.

    Args:
        frame: Source BGR image.
        box: Bounding box as x1, y1, x2, y2.
        padding: Pixels to add around the bounding box.

    Returns:
        np.ndarray: Cropped BGR image, or an empty array if the crop is invalid.
    """
    if frame is None or frame.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, int(x1) - padding)
    y1 = max(0, int(y1) - padding)
    x2 = min(width, int(x2) + padding)
    y2 = min(height, int(y2) + padding)
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return frame[y1:y2, x1:x2].copy()


def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a frame to a fixed size using area interpolation.

    Args:
        frame: Source image.
        width: Target width in pixels.
        height: Target height in pixels.

    Returns:
        np.ndarray: Resized image.

    Raises:
        ValueError: If frame is empty or dimensions are invalid.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Cannot resize an empty frame")
    if width <= 0 or height <= 0:
        raise ValueError("Resize dimensions must be positive")
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def preprocess_frame_for_detector(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize, normalize, and convert a BGR frame to RGB for detection.

    Args:
        frame: Source BGR frame.
        width: Target detector width.
        height: Target detector height.

    Returns:
        np.ndarray: RGB float32 image in the 0.0 to 1.0 range.
    """
    resized = resize_frame(frame, width, height)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0)


def scale_box(
    box: Tuple[int, int, int, int],
    source_size: Tuple[int, int],
    target_size: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """Scale a bounding box from source image size to target image size.

    Args:
        box: Bounding box in source coordinates.
        source_size: Source width and height.
        target_size: Target width and height.

    Returns:
        Tuple[int, int, int, int]: Scaled box in target coordinates.
    """
    source_w, source_h = source_size
    target_w, target_h = target_size
    if source_w <= 0 or source_h <= 0:
        return box
    scale_x = float(target_w) / float(source_w)
    scale_y = float(target_h) / float(source_h)
    x1, y1, x2, y2 = box
    return (
        int(round(x1 * scale_x)),
        int(round(y1 * scale_y)),
        int(round(x2 * scale_x)),
        int(round(y2 * scale_y)),
    )


@contextmanager
def timer() -> Generator[List[float], None, None]:
    """Measure elapsed time using time.perf_counter.

    Yields:
        List[float]: A one-item mutable list containing elapsed seconds after exit.
    """
    elapsed = [0.0]
    start = time.perf_counter()
    try:
        yield elapsed
    finally:
        elapsed[0] = time.perf_counter() - start


class FPSCounter:
    """Rolling FPS counter over a fixed number of frames."""

    def __init__(self, window_size: int = 30) -> None:
        """Initialize the FPS counter.

        Args:
            window_size: Number of frame intervals used for rolling average.
        """
        self.window_size = max(1, int(window_size))
        self.frame_times: Deque[float] = deque(maxlen=self.window_size)
        self.last_tick: Optional[float] = None

    def update(self) -> float:
        """Record one frame and return the current rolling FPS.

        Returns:
            float: Rolling average frames per second.
        """
        now = time.perf_counter()
        if self.last_tick is not None:
            delta = now - self.last_tick
            if delta > 0:
                self.frame_times.append(delta)
        self.last_tick = now
        return self.fps()

    def fps(self) -> float:
        """Return the rolling average FPS.

        Returns:
            float: Frames per second, or 0.0 until at least one interval exists.
        """
        if not self.frame_times:
            return 0.0
        average = sum(self.frame_times) / float(len(self.frame_times))
        if average <= 0:
            return 0.0
        return 1.0 / average

    def reset(self) -> None:
        """Clear all recorded frame intervals."""
        self.frame_times.clear()
        self.last_tick = None


def load_model_safe(loader: Any, device: str = "cuda") -> Tuple[Any, str]:
    """Load a model with CUDA OOM fallback to CPU.

    Args:
        loader: Callable accepting a device string and returning a model.
        device: Preferred device name.

    Returns:
        Tuple[Any, str]: Loaded model and actual device name.

    Raises:
        RuntimeError: If loading fails on both preferred device and CPU.
    """
    try:
        return loader(device), device
    except RuntimeError as exc:
        message = str(exc).lower()
        if "out of memory" not in message and "cuda" not in message:
            raise
        logging.getLogger(__name__).warning("Model load failed on %s, falling back to CPU: %s", device, exc)
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as cache_exc:
            logging.getLogger(__name__).debug("CUDA cache clear failed: %s", cache_exc)
        gc.collect()
        return loader("cpu"), "cpu"


def configure_logging(log_dir: Path) -> None:
    """Configure console and file logging for the project.

    Args:
        log_dir: Directory where application log file should be written.
    """
    ensure_dir(log_dir)
    log_path = log_dir / "anpr_ocr.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(str(log_path)),
        ],
    )
