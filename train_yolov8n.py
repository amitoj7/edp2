"""Training launcher for YOLOv8n custom license plate detector."""

import argparse
import logging
import shutil
from pathlib import Path

from config import get_config
from utils import ensure_dir

def parse_args() -> argparse.Namespace:
    """Parse YOLOv8 training arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    config = get_config()
    parser = argparse.ArgumentParser(description="Train YOLOv8n for license plate detection")
    parser.add_argument("--epochs", type=int, default=config.training.epochs)
    parser.add_argument("--batch", type=int, default=config.training.batch_size)
    parser.add_argument("--img", type=int, default=config.training.image_size)
    parser.add_argument("--data", type=Path, default=config.training.dataset_yaml)
    return parser.parse_args()


def main() -> None:
    """Launch YOLOv8n training and copy best.pt to weights."""
    args = parse_args()
    config = get_config()
    ensure_dir(config.model.weights_dir)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics==8.0.20 before training YOLOv8n") from exc
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(args.data),
        imgsz=args.img,
        epochs=args.epochs,
        batch=args.batch,
        workers=config.training.workers,
        device=0,
        project=str(config.training.project_dir / "yolov8"),
        name="anpr_yolov8n",
        cache=False,
        pretrained=True,
        patience=25,
        optimizer="SGD",
        verbose=True,
    )
    save_dir = Path(getattr(results, "save_dir", config.training.project_dir / "yolov8" / "anpr_yolov8n"))
    best_path = save_dir / "weights" / "best.pt"
    if best_path.exists():
        shutil.copy2(str(best_path), str(config.model.yolov8_weights))
        print("Saved best weights to %s" % config.model.yolov8_weights)
    else:
        logging.getLogger(__name__).warning("Training finished but best.pt was not found at %s", best_path)


if __name__ == "__main__":
    main()
