from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageEnhance


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: int
    mask_path: Path | None


@dataclass
class CategoryRecords:
    category: str
    train: list[ImageRecord]
    test: list[ImageRecord]


def _image_files(path: Path) -> list[Path]:
    return sorted(
        item for item in path.iterdir()
        # macOS resource-fork sidecars (for example ._IMG_0001.png) are not images.
        if item.is_file()
        and not item.name.startswith("._")
        and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def _is_mvtec_root(root: Path, category: str) -> bool:
    category_root = root / category
    return (category_root / "train" / "good").is_dir() and (category_root / "test").is_dir()


def _is_visa_root(root: Path) -> bool:
    return (root / "split_csv" / "1cls.csv").is_file()


def _is_aebad_root(root: Path) -> bool:
    """Return whether *root* uses the single-category AeBAD-S directory layout."""
    return (
        (root / "train" / "good").is_dir()
        and (root / "test" / "good").is_dir()
        and (root / "ground_truth").is_dir()
    )


def _recursive_image_files(path: Path) -> list[Path]:
    return sorted(
        item
        for item in path.rglob("*")
        if item.is_file()
        and not item.name.startswith("._")
        and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def _load_aebad_s(root: Path, category: str) -> CategoryRecords:
    """Load AeBAD-S, whose conditions are nested below each split/type directory."""
    if category != "aebad_s":
        raise FileNotFoundError(
            f"AeBAD-S has one category named 'aebad_s', received: {category!r}"
        )

    train = [ImageRecord(path, 0, None) for path in _recursive_image_files(root / "train" / "good")]
    test: list[ImageRecord] = []
    for defect_dir in sorted((root / "test").iterdir()):
        if not defect_dir.is_dir():
            continue
        label = 0 if defect_dir.name == "good" else 1
        for image_path in _recursive_image_files(defect_dir):
            mask_path = None
            if label == 1:
                condition = image_path.parent.name
                candidate = root / "ground_truth" / defect_dir.name / condition / image_path.name
                if not candidate.is_file():
                    raise FileNotFoundError(f"Missing AeBAD-S mask for {image_path}: {candidate}")
                mask_path = candidate
            test.append(ImageRecord(image_path, label, mask_path))

    if not train or not test:
        raise RuntimeError(f"Incomplete AeBAD-S dataset: {root}")
    return CategoryRecords(category=category, train=train, test=test)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def list_categories(root: Path) -> list[str]:
    if _is_aebad_root(root):
        return ["aebad_s"]

    split_csv = root / "split_csv" / "1cls.csv"
    if split_csv.is_file():
        rows = _read_csv_rows(split_csv)
        return sorted({row["object"] for row in rows if row.get("object")})

    categories = []
    for path in sorted(root.iterdir()):
        if _is_mvtec_root(root, path.name):
            categories.append(path.name)
        elif (path / "image_anno.csv").is_file():
            categories.append(path.name)
    return categories


def load_category(root: Path, category: str) -> CategoryRecords:
    if _is_aebad_root(root):
        return _load_aebad_s(root, category)

    category_root = root / category
    if not category_root.exists():
        raise FileNotFoundError(f"Dataset category does not exist: {category_root}")

    visa_split_csv = root / "split_csv" / "1cls.csv"
    if visa_split_csv.is_file():
        rows = _read_csv_rows(visa_split_csv)
        category_rows = [row for row in rows if row.get("object") == category]
        if not category_rows:
            raise FileNotFoundError(f"VisA category does not exist: {category_root}")

        train: list[ImageRecord] = []
        test: list[ImageRecord] = []
        for row in category_rows:
            image_path = root / row["image"]
            mask_value = row.get("mask", "").strip()
            mask_path = (root / mask_value) if mask_value else None
            is_normal = row.get("label", "").strip().lower() == "normal"
            split = row.get("split", "").strip().lower()

            if split == "train" and is_normal:
                train.append(ImageRecord(image_path, 0, None))
            if split == "test":
                test.append(ImageRecord(image_path, 0 if is_normal else 1, mask_path if not is_normal else None))

        if not train or not test:
            raise RuntimeError(f"Incomplete VisA category: {category_root}")
        return CategoryRecords(category=category, train=train, test=test)

    image_anno = category_root / "image_anno.csv"
    if image_anno.is_file():
        rows = _read_csv_rows(image_anno)
        train: list[ImageRecord] = []
        test: list[ImageRecord] = []
        for row in rows:
            image_path = root / row["image"]
            mask_value = row.get("mask", "").strip()
            mask_path = (root / mask_value) if mask_value else None
            is_normal = row.get("label", "").strip().lower() == "normal"
            record = ImageRecord(image_path, 0 if is_normal else 1, mask_path if not is_normal else None)
            test.append(record)
            if is_normal:
                train.append(ImageRecord(image_path, 0, None))

        if not train or not test:
            raise RuntimeError(f"Incomplete VisA category: {category_root}")
        return CategoryRecords(category=category, train=train, test=test)

    train_dir = category_root / "train" / "good"
    train = [ImageRecord(path, 0, None) for path in _image_files(train_dir)]

    test: list[ImageRecord] = []
    for defect_dir in sorted((category_root / "test").iterdir()):
        if not defect_dir.is_dir():
            continue
        label = 0 if defect_dir.name == "good" else 1
        for image_path in _image_files(defect_dir):
            mask_path = None
            if label == 1:
                candidate = category_root / "ground_truth" / defect_dir.name / f"{image_path.stem}_mask{image_path.suffix}"
                mask_path = candidate if candidate.exists() else None
            test.append(ImageRecord(image_path, label, mask_path))

    if not train or not test:
        raise RuntimeError(f"Incomplete MVTec category: {category_root}")
    return CategoryRecords(category=category, train=train, test=test)


def image_to_tensor(
    path: Path,
    image_size: int,
    augmentation: dict | None = None,
    preprocessing: dict | None = None,
    seed: int = 0,
) -> tuple[torch.Tensor, tuple[int, int]]:
    image = Image.open(path).convert("RGB")
    original_size = (image.height, image.width)
    if augmentation and bool(augmentation.get("enabled", False)):
        rng = np.random.default_rng(seed)
        crop_low, crop_high = augmentation.get("crop_scale", [0.90, 1.0])
        crop_scale = float(rng.uniform(float(crop_low), float(crop_high)))
        crop_w = max(1, int(round(image.width * crop_scale)))
        crop_h = max(1, int(round(image.height * crop_scale)))
        left = int(rng.integers(0, image.width - crop_w + 1))
        top = int(rng.integers(0, image.height - crop_h + 1))
        image = image.crop((left, top, left + crop_w, top + crop_h))
        brightness = float(rng.uniform(*augmentation.get("brightness", [0.85, 1.15])))
        contrast = float(rng.uniform(*augmentation.get("contrast", [0.85, 1.15])))
        saturation = float(rng.uniform(*augmentation.get("saturation", [0.90, 1.10])))
        image = ImageEnhance.Brightness(image).enhance(brightness)
        image = ImageEnhance.Contrast(image).enhance(contrast)
        image = ImageEnhance.Color(image).enhance(saturation)
    image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    if preprocessing and bool(preprocessing.get("enabled", False)):
        strategy = str(preprocessing.get("strategy", "lab_clahe")).lower()
        if strategy != "lab_clahe":
            raise ValueError(f"Unknown preprocessing strategy: {strategy}")
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "LAB CLAHE preprocessing requires opencv-python-headless. "
                "Install it with: python -m pip install opencv-python-headless"
            ) from exc
        array_uint8 = np.asarray(image, dtype=np.uint8)
        lab = cv2.cvtColor(array_uint8, cv2.COLOR_RGB2LAB)
        grid = preprocessing.get("tile_grid_size", [8, 8])
        clahe = cv2.createCLAHE(
            clipLimit=float(preprocessing.get("clip_limit", 2.0)),
            tileGridSize=(int(grid[0]), int(grid[1])),
        )
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        image = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(array.transpose(2, 0, 1)).contiguous()
    return tensor, original_size


def batch_images(records: Iterable[ImageRecord], image_size: int, batch_size: int):
    records = list(records)
    for start in range(0, len(records), batch_size):
        current = records[start:start + batch_size]
        tensors, sizes = zip(*(image_to_tensor(item.path, image_size) for item in current))
        yield torch.stack(tensors, dim=0), list(sizes)
