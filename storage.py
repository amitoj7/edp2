"""SQLite, CSV, cropped-image storage, and duplicate suppression."""

import csv
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import AppConfig
from utils import ensure_dir

@dataclass
class StorageResult:
    """Result returned after attempting to store one detection."""

    stored: bool
    accepted: bool
    duplicate: bool
    image_path: Optional[Path]
    error: Optional[str]


class DetectionStorage:
    """Dual-write storage layer with duplicate suppression."""

    def __init__(self, config: AppConfig) -> None:
        """Open SQLite connection and prepare CSV/database files.

        Args:
            config: Application configuration.
        """
        self.config = config
        self.last_seen: Dict[str, float] = {}
        self.last_write_ok = True
        self.connection = None
        if self.config.storage.enabled:
            ensure_dir(self.config.storage.database_path.parent)
            ensure_dir(self.config.storage.csv_path.parent)
            ensure_dir(self.config.storage.detections_dir)
            self.connection = sqlite3.connect(str(self.config.storage.database_path))
            self._create_schema()
            self._create_csv()

    def _create_schema(self) -> None:
        """Create the detections table when it does not exist."""
        try:
            with self.connection:
                self.connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS detections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        plate_text TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        timestamp TEXT NOT NULL,
                        image_path TEXT NOT NULL,
                        model_used TEXT NOT NULL,
                        fps REAL NOT NULL
                    )
                    """
                )
        except sqlite3.Error as exc:
            self.last_write_ok = False
            logging.getLogger(__name__).error("Database schema creation failed: %s", exc)
            raise

    def _create_csv(self) -> None:
        """Create the CSV file with header when it does not exist."""
        if self.config.storage.csv_path.exists():
            return
        try:
            with self.config.storage.csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["id", "plate_text", "confidence", "timestamp", "image_path", "model_used", "fps"]
                )
        except OSError as exc:
            self.last_write_ok = False
            logging.getLogger(__name__).error("CSV creation failed: %s", exc)
            raise

    def is_duplicate(self, plate_text: str, now_seconds: float) -> bool:
        """Check whether a plate was seen within the duplicate window.

        Args:
            plate_text: Cleaned plate text.
            now_seconds: Current monotonic timestamp from time.perf_counter.

        Returns:
            bool: True if storage should be skipped as a duplicate.
        """
        last = self.last_seen.get(plate_text)
        if last is None:
            return False
        return (now_seconds - last) < self.config.storage.duplicate_window_seconds

    def mark_seen(self, plate_text: str, now_seconds: float) -> None:
        """Update the in-memory last-seen timestamp for a plate.

        Args:
            plate_text: Cleaned plate text.
            now_seconds: Current monotonic timestamp.
        """
        self.last_seen[plate_text] = now_seconds

    def save_detection(
        self,
        plate_text: str,
        confidence: float,
        crop_bgr: np.ndarray,
        model_used: str,
        fps: float,
        now_seconds: float,
    ) -> StorageResult:
        """Save a detection to image, SQLite, and CSV unless it is duplicate.

        Args:
            plate_text: Cleaned OCR plate text.
            confidence: OCR confidence.
            crop_bgr: Cropped BGR plate image.
            model_used: Detector model name.
            fps: Current rolling FPS.
            now_seconds: Current monotonic timestamp from time.perf_counter.

        Returns:
            StorageResult: Storage outcome.
        """
        if self.is_duplicate(plate_text, now_seconds):
            return StorageResult(False, False, True, None, None)
        self.mark_seen(plate_text, now_seconds)
        if not self.config.storage.enabled:
            self.last_write_ok = True
            return StorageResult(False, True, False, None, None)
        timestamp = datetime.now().isoformat()
        image_path, image_error = self._save_crop(crop_bgr, plate_text, timestamp)
        if image_path is None:
            self.last_write_ok = False
            return StorageResult(False, False, False, None, image_error)
        try:
            row_id = self._write_sqlite(plate_text, confidence, timestamp, image_path, model_used, fps)
            self._write_csv(row_id, plate_text, confidence, timestamp, image_path, model_used, fps)
            self.last_write_ok = True
            return StorageResult(True, True, False, image_path, None)
        except (sqlite3.Error, OSError) as exc:
            self.last_write_ok = False
            logging.getLogger(__name__).error("Detection storage failed: %s", exc)
            return StorageResult(False, False, False, image_path, str(exc))

    def _save_crop(
        self,
        crop_bgr: np.ndarray,
        plate_text: str,
        timestamp: str,
    ) -> Tuple[Optional[Path], Optional[str]]:
        """Save a cropped plate image under detections/YYYY-MM-DD.

        Args:
            crop_bgr: Cropped plate image.
            plate_text: Cleaned plate text.
            timestamp: ISO timestamp string.

        Returns:
            Tuple[Optional[Path], Optional[str]]: Saved path and error string.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return None, "empty crop"
        if not self.config.storage.save_images:
            return self.config.storage.detections_dir / "not_saved.jpg", None
        day = timestamp[:10]
        directory = self.config.storage.detections_dir / day
        try:
            ensure_dir(directory)
            safe_timestamp = timestamp.replace(":", "-").replace(".", "-")
            image_path = directory / ("%s_%s%s" % (safe_timestamp, plate_text, self.config.storage.image_extension))
            params = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.storage.jpeg_quality)]
            ok = cv2.imwrite(str(image_path), crop_bgr, params)
            if not ok:
                return None, "cv2.imwrite returned False"
            return image_path, None
        except OSError as exc:
            logging.getLogger(__name__).warning("Could not save crop image, continuing: %s", exc)
            return None, str(exc)

    def _write_sqlite(
        self,
        plate_text: str,
        confidence: float,
        timestamp: str,
        image_path: Path,
        model_used: str,
        fps: float,
    ) -> int:
        """Write one detection row to SQLite.

        Args:
            plate_text: Cleaned plate text.
            confidence: OCR confidence.
            timestamp: ISO timestamp.
            image_path: Saved crop image path.
            model_used: Detector model name.
            fps: Current FPS.

        Returns:
            int: SQLite row id.
        """
        if self.connection is None:
            raise sqlite3.Error("Storage connection is not available")
        cursor = self.connection.cursor()
        cursor.execute(
            """
            INSERT INTO detections (plate_text, confidence, timestamp, image_path, model_used, fps)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (plate_text, confidence, timestamp, str(image_path), model_used, fps),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def _write_csv(
        self,
        row_id: int,
        plate_text: str,
        confidence: float,
        timestamp: str,
        image_path: Path,
        model_used: str,
        fps: float,
    ) -> None:
        """Append one detection row to CSV.

        Args:
            row_id: SQLite row id.
            plate_text: Cleaned plate text.
            confidence: OCR confidence.
            timestamp: ISO timestamp.
            image_path: Saved crop image path.
            model_used: Detector model name.
            fps: Current FPS.
        """
        with self.config.storage.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([row_id, plate_text, confidence, timestamp, str(image_path), model_used, fps])

    def close(self) -> None:
        """Close the SQLite connection safely."""
        if self.connection is None:
            return
        try:
            self.connection.close()
        except sqlite3.Error as exc:
            logging.getLogger(__name__).warning("Database close failed: %s", exc)
