"""Central configuration for the Jetson Nano ANPR/OCR project."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class ModelConfig:
    """Stores all detector model paths and runtime thresholds."""

    default_model: str = "yolov5s"
    available_models: List[str] = field(default_factory=lambda: ["yolov5s", "yolov8n"])
    weights_dir: Path = Path("weights")
    yolov5_repo_dir: Path = Path("yolov5")
    yolov5_weights: Path = Path("weights") / "yolov5s_best.pt"
    yolov8_weights: Path = Path("weights") / "yolov8n_best.pt"
    confidence_threshold: float = 0.50
    iou_threshold: float = 0.45
    batch_size: int = 1
    input_width: int = 640
    input_height: int = 640
    use_fp16: bool = False


@dataclass
class CameraConfig:
    """Stores OpenCV camera capture settings."""

    camera_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30


@dataclass
class OCRConfig:
    """Stores EasyOCR and text post-processing settings."""

    languages: List[str] = field(default_factory=lambda: ["en"])
    min_confidence: float = 0.40
    min_text_length: int = 4
    allowlist: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    upscale_factor: int = 2


@dataclass
class StorageConfig:
    """Stores database, CSV, image, and duplicate suppression settings."""

    database_path: Path = Path("logs") / "detections.db"
    csv_path: Path = Path("logs") / "detections.csv"
    detections_dir: Path = Path("detections")
    duplicate_window_seconds: float = 5.0
    image_extension: str = ".jpg"
    jpeg_quality: int = 90


@dataclass
class VisualConfig:
    """Stores OpenCV colors and annotation styling."""

    green: Tuple[int, int, int] = (0, 200, 0)
    yellow: Tuple[int, int, int] = (0, 220, 255)
    red: Tuple[int, int, int] = (0, 0, 255)
    white: Tuple[int, int, int] = (255, 255, 255)
    black: Tuple[int, int, int] = (0, 0, 0)
    font_scale: float = 0.65
    font_thickness: int = 2
    box_thickness: int = 2


@dataclass
class TrainingConfig:
    """Stores conservative training defaults for small GPU deployment."""

    dataset_yaml: Path = Path("dataset.yaml")
    epochs: int = 80
    image_size: int = 640
    batch_size: int = 8
    workers: int = 2
    project_dir: Path = Path("runs")
    yolo_class_names: List[str] = field(default_factory=lambda: ["license_plate"])


@dataclass
class AppConfig:
    """Top-level project configuration object passed across modules."""

    project_root: Path = Path(__file__).resolve().parent
    model: ModelConfig = field(default_factory=ModelConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def resolve_paths(self) -> "AppConfig":
        """Resolve all relative Path values against the project root.

        Returns:
            AppConfig: The same configuration instance with absolute paths.
        """
        self.model.weights_dir = self.project_root / self.model.weights_dir
        self.model.yolov5_repo_dir = self.project_root / self.model.yolov5_repo_dir
        self.model.yolov5_weights = self.project_root / self.model.yolov5_weights
        self.model.yolov8_weights = self.project_root / self.model.yolov8_weights
        self.storage.database_path = self.project_root / self.storage.database_path
        self.storage.csv_path = self.project_root / self.storage.csv_path
        self.storage.detections_dir = self.project_root / self.storage.detections_dir
        self.training.dataset_yaml = self.project_root / self.training.dataset_yaml
        self.training.project_dir = self.project_root / self.training.project_dir
        return self

    def model_weight_map(self) -> Dict[str, Path]:
        """Return a mapping from supported model name to weight path.

        Returns:
            Dict[str, Path]: Model name to absolute weight path.
        """
        return {
            "yolov5s": self.model.yolov5_weights,
            "yolov8n": self.model.yolov8_weights,
        }


def get_config() -> AppConfig:
    """Create a fully resolved application configuration.

    Returns:
        AppConfig: Resolved application configuration.
    """
    return AppConfig().resolve_paths()
