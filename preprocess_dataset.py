"""Merge and validate plate datasets into YOLO train/val/test splits."""

import argparse
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import yaml

from config import get_config
from utils import ensure_dir


def parse_args() -> argparse.Namespace:
    """Parse dataset preprocessing arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Merge ILP and DataCluster datasets into YOLO format")
    parser.add_argument("--ilp", type=Path, required=True, help="ILP dataset root with images/ and labels/")
    parser.add_argument("--datacluster", type=Path, required=True, help="DataCluster dataset root with images/ and labels/")
    parser.add_argument("--output", type=Path, default=Path("data"), help="Output dataset root")
    parser.add_argument("--seed", type=int, default=42, help="Random split seed")
    return parser.parse_args()


def collect_pairs(dataset_root: Path) -> List[Tuple[Path, Path]]:
    """Collect valid image and label path pairs from one dataset.

    Args:
        dataset_root: Dataset root containing images and labels directories.

    Returns:
        List[Tuple[Path, Path]]: Image and label pairs.
    """
    images_dir = dataset_root / "images"
    labels_dir = dataset_root / "labels"
    suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    pairs: List[Tuple[Path, Path]] = []
    if not images_dir.exists() or not labels_dir.exists():
        return pairs
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in suffixes:
            continue
        label_path = labels_dir / ("%s.txt" % image_path.stem)
        if label_path.exists():
            pairs.append((image_path, label_path))
    return pairs


def valid_label(label_path: Path) -> bool:
    """Validate that a YOLO label file is non-empty and well-formed.

    Args:
        label_path: Label file path.

    Returns:
        bool: True if all labels are valid.
    """
    try:
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            return False
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                return False
            values = [float(part) for part in parts[1:]]
            if any(value < 0.0 or value > 1.0 for value in values):
                return False
        return True
    except (OSError, ValueError):
        return False


def readable_image(image_path: Path) -> bool:
    """Check whether OpenCV can read an image.

    Args:
        image_path: Image path.

    Returns:
        bool: True if image is readable.
    """
    image = cv2.imread(str(image_path))
    return image is not None and image.size > 0


def split_pairs(pairs: List[Tuple[Path, Path]], seed: int) -> Dict[str, List[Tuple[Path, Path]]]:
    """Split image-label pairs into 70/15/15 train/val/test groups.

    Args:
        pairs: Valid pairs.
        seed: Random seed.

    Returns:
        Dict[str, List[Tuple[Path, Path]]]: Split name to pairs.
    """
    random.Random(seed).shuffle(pairs)
    total = len(pairs)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)
    return {
        "train": pairs[:train_end],
        "val": pairs[train_end:val_end],
        "test": pairs[val_end:],
    }


def copy_split(split_name: str, pairs: List[Tuple[Path, Path]], output_root: Path) -> None:
    """Copy one split into YOLO images and labels folders.

    Args:
        split_name: Split name.
        pairs: Image-label pairs.
        output_root: Output dataset root.
    """
    image_out = output_root / split_name / "images"
    label_out = output_root / split_name / "labels"
    ensure_dir(image_out)
    ensure_dir(label_out)
    for index, pair in enumerate(pairs):
        image_path, label_path = pair
        prefix = "%s_%06d" % (split_name, index)
        shutil.copy2(str(image_path), str(image_out / ("%s%s" % (prefix, image_path.suffix.lower()))))
        shutil.copy2(str(label_path), str(label_out / ("%s.txt" % prefix)))


def write_dataset_yaml(output_root: Path, project_root: Path) -> None:
    """Write dataset.yaml for YOLOv5 and YOLOv8.

    Args:
        output_root: Dataset output root.
        project_root: Project root containing dataset.yaml.
    """
    data = {
        "path": str(output_root.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 1,
        "names": ["license_plate"],
    }
    yaml_path = project_root / "dataset.yaml"
    with yaml_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def main() -> None:
    """Run one-time dataset merge and validation."""
    args = parse_args()
    config = get_config()
    output_root = args.output if args.output.is_absolute() else config.project_root / args.output
    raw_pairs = collect_pairs(args.ilp) + collect_pairs(args.datacluster)
    valid_pairs: List[Tuple[Path, Path]] = []
    corrupt_images = 0
    invalid_labels = 0
    for image_path, label_path in raw_pairs:
        if not readable_image(image_path):
            corrupt_images += 1
            continue
        if not valid_label(label_path):
            invalid_labels += 1
            continue
        valid_pairs.append((image_path, label_path))
    splits = split_pairs(valid_pairs, args.seed)
    for split_name, split_values in splits.items():
        copy_split(split_name, split_values, output_root)
    write_dataset_yaml(output_root, config.project_root)
    print("Dataset preprocessing complete")
    print("Raw pairs: %d" % len(raw_pairs))
    print("Valid pairs: %d" % len(valid_pairs))
    print("Corrupt images removed: %d" % corrupt_images)
    print("Invalid labels removed: %d" % invalid_labels)
    for split_name in ["train", "val", "test"]:
        print("%s: %d" % (split_name, len(splits[split_name])))


if __name__ == "__main__":
    main()
