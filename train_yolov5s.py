"""Training launcher for YOLOv5s custom license plate detector."""

import argparse
import logging
import subprocess
from pathlib import Path
from typing import List

from config import get_config
from utils import ensure_dir

def parse_args() -> argparse.Namespace:
    """Parse YOLOv5 training arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    config = get_config()
    parser = argparse.ArgumentParser(description="Train YOLOv5s for license plate detection")
    parser.add_argument("--epochs", type=int, default=config.training.epochs)
    parser.add_argument("--batch", type=int, default=config.training.batch_size)
    parser.add_argument("--img", type=int, default=config.training.image_size)
    parser.add_argument("--data", type=Path, default=config.training.dataset_yaml)
    return parser.parse_args()


def run_command(command: List[str], cwd: Path) -> None:
    """Run a subprocess and stream output.

    Args:
        command: Command list.
        cwd: Working directory.

    Raises:
        RuntimeError: If the subprocess exits non-zero.
    """
    process = subprocess.Popen(command, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if process.stdout is not None:
        for line in process.stdout:
            print(line.rstrip())
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError("Command failed with exit code %d: %s" % (return_code, " ".join(command)))


def clone_yolov5(repo_dir: Path) -> None:
    """Clone the YOLOv5 repository if it is not present.

    Args:
        repo_dir: Destination repository path.
    """
    if repo_dir.exists():
        return
    run_command(["git", "clone", "--depth", "1", "https://github.com/ultralytics/yolov5.git", str(repo_dir)], repo_dir.parent)


def main() -> None:
    """Launch YOLOv5s training with Nano-conscious defaults."""
    args = parse_args()
    config = get_config()
    ensure_dir(config.model.weights_dir)
    clone_yolov5(config.model.yolov5_repo_dir)
    command = [
        "python3",
        "train.py",
        "--img",
        str(args.img),
        "--batch",
        str(args.batch),
        "--epochs",
        str(args.epochs),
        "--data",
        str(args.data),
        "--weights",
        "yolov5s.pt",
        "--name",
        "anpr_yolov5s",
        "--project",
        str(config.training.project_dir / "yolov5"),
        "--workers",
        str(config.training.workers),
        "--cache",
        "ram",
    ]
    run_command(command, config.model.yolov5_repo_dir)
    best_path = config.training.project_dir / "yolov5" / "anpr_yolov5s" / "weights" / "best.pt"
    if best_path.exists():
        config.model.yolov5_weights.write_bytes(best_path.read_bytes())
        print("Saved best weights to %s" % config.model.yolov5_weights)
    else:
        logging.getLogger(__name__).warning("Training finished but best.pt was not found at %s", best_path)


if __name__ == "__main__":
    main()
