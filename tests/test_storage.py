"""Unit tests for SQLite, CSV, and duplicate-suppression storage."""

import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from storage import DetectionStorage


class StorageTestCase(unittest.TestCase):
    """Tests for detection storage."""

    def make_storage(self, tmp_path: Path) -> DetectionStorage:
        """Create a storage instance rooted in a temporary directory.

        Args:
            tmp_path: Temporary test root.

        Returns:
            DetectionStorage: Configured storage instance.
        """
        config = get_config()
        config.storage.enabled = True
        config.storage.save_images = False
        config.storage.database_path = tmp_path / "logs" / "detections.db"
        config.storage.csv_path = tmp_path / "logs" / "detections.csv"
        config.storage.detections_dir = tmp_path / "detections"
        return DetectionStorage(config)

    def test_save_detection_writes_db_csv_and_image(self) -> None:
        """Verify a detection is written to all storage targets."""
        with tempfile.TemporaryDirectory() as tmp:
            storage = self.make_storage(Path(tmp))
            crop = np.full((20, 60, 3), 255, dtype=np.uint8)
            result = storage.save_detection("MH12AB1234", 0.9, crop, "yolov5s", 12.3, time.perf_counter())
            self.assertTrue(result.stored)
            self.assertTrue(result.accepted)
            self.assertIsNotNone(result.image_path)
            self.assertTrue(storage.config.storage.csv_path.exists())
            count = storage.connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
            self.assertEqual(count, 1)
            storage.close()

    def test_duplicate_detection_is_suppressed(self) -> None:
        """Verify the same plate is not written twice inside the duplicate window."""
        with tempfile.TemporaryDirectory() as tmp:
            storage = self.make_storage(Path(tmp))
            crop = np.full((20, 60, 3), 255, dtype=np.uint8)
            now = time.perf_counter()
            first = storage.save_detection("MH12AB1234", 0.9, crop, "yolov5s", 12.3, now)
            second = storage.save_detection("MH12AB1234", 0.9, crop, "yolov5s", 12.3, now + 1.0)
            self.assertTrue(first.stored)
            self.assertTrue(second.duplicate)
            count = storage.connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
            self.assertEqual(count, 1)
            storage.close()

    def test_disabled_storage_accepts_without_writing(self) -> None:
        """Verify disabled storage mode skips DB and disk writes."""
        with tempfile.TemporaryDirectory() as tmp:
            config = get_config()
            config.storage.enabled = False
            config.storage.save_images = False
            config.storage.database_path = Path(tmp) / "logs" / "detections.db"
            config.storage.csv_path = Path(tmp) / "logs" / "detections.csv"
            config.storage.detections_dir = Path(tmp) / "detections"
            storage = DetectionStorage(config)
            crop = np.full((20, 60, 3), 255, dtype=np.uint8)
            result = storage.save_detection("MH12AB1234", 0.9, crop, "yolov8n", 11.0, time.perf_counter())
            self.assertFalse(result.stored)
            self.assertTrue(result.accepted)
            self.assertFalse(config.storage.database_path.exists())
            self.assertFalse(config.storage.csv_path.exists())
            storage.close()

    def test_schema_contains_required_columns(self) -> None:
        """Verify SQLite schema has the required production columns."""
        with tempfile.TemporaryDirectory() as tmp:
            storage = self.make_storage(Path(tmp))
            rows = storage.connection.execute("PRAGMA table_info(detections)").fetchall()
            columns = [row[1] for row in rows]
            self.assertEqual(
                columns,
                ["id", "plate_text", "confidence", "timestamp", "image_path", "model_used", "fps"],
            )
            storage.close()


if __name__ == "__main__":
    unittest.main()
