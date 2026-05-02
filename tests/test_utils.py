"""Unit tests for shared utility helpers."""

import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import FPSCounter, crop_plate, ensure_dir, preprocess_frame_for_detector, resize_frame, scale_box, timer


class UtilsTestCase(unittest.TestCase):
    """Tests for utility functions."""

    def test_crop_plate_with_padding_clamps_to_frame(self) -> None:
        """Verify crop padding never exceeds image boundaries."""
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        crop = crop_plate(frame, (0, 0, 20, 20), padding=10)
        self.assertEqual(crop.shape[:2], (30, 30))

    def test_resize_frame_returns_requested_shape(self) -> None:
        """Verify resize_frame returns exact target dimensions."""
        frame = np.zeros((20, 30, 3), dtype=np.uint8)
        resized = resize_frame(frame, 64, 32)
        self.assertEqual(resized.shape[:2], (32, 64))

    def test_preprocess_frame_for_detector_returns_rgb_float(self) -> None:
        """Verify detector preprocessing emits normalized RGB data."""
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        frame[:, :, 2] = 255
        processed = preprocess_frame_for_detector(frame, 8, 8)
        self.assertEqual(processed.shape, (8, 8, 3))
        self.assertEqual(str(processed.dtype), "float32")
        self.assertAlmostEqual(float(processed[0, 0, 0]), 1.0)

    def test_scale_box_maps_coordinates(self) -> None:
        """Verify box scaling from detector space to frame space."""
        scaled = scale_box((10, 10, 20, 20), (100, 100), (200, 300))
        self.assertEqual(scaled, (20, 30, 40, 60))

    def test_timer_records_elapsed_time(self) -> None:
        """Verify timer context manager records a positive elapsed value."""
        with timer() as elapsed:
            time.sleep(0.001)
        self.assertGreater(elapsed[0], 0.0)

    def test_fps_counter_produces_non_negative_fps(self) -> None:
        """Verify FPSCounter returns non-negative rolling FPS."""
        counter = FPSCounter(window_size=2)
        counter.update()
        time.sleep(0.001)
        fps = counter.update()
        self.assertGreaterEqual(fps, 0.0)

    def test_ensure_dir_creates_directory(self) -> None:
        """Verify ensure_dir creates nested directories."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "a" / "b"
            ensure_dir(target)
            self.assertTrue(target.exists())


if __name__ == "__main__":
    unittest.main()
