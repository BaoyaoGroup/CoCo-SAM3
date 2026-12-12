"""Image/mask discovery and label transforms matching the archived protocols."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image

CITY_LABEL_IDS = (
    7,
    8,
    11,
    12,
    13,
    17,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    31,
    32,
    33,
)


@dataclass(frozen=True)
class Sample:
    key: str
    image: Path
    label: Path
    label_encoding: str


def discover_samples(cfg, data_root):
    spec = cfg["data"]
    root = Path(data_root).expanduser() / spec["root"]
    images = root / spec["image_dir"]
    labels = root / spec["label_dir"]
    image_suffix, label_suffix = spec["image_suffix"], spec["label_suffix"]
    if not images.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {images}. See the dataset preparation section in README.md"
        )
    if spec.get("split"):
        split = root / spec["split"]
        if not split.is_file():
            raise FileNotFoundError(split)
        keys = [
            line.split()[0] for line in split.read_text().splitlines() if line.strip()
        ]
    else:
        keys = sorted(
            str(p.relative_to(images))[: -len(image_suffix)]
            for p in images.rglob(f"*{image_suffix}")
        )
    if not keys:
        raise ValueError(f"No images found in {images}")
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate image identifiers in the evaluation split")
    result = []
    for key in keys:
        if Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError(f"Unsafe split entry: {key}")
        image, label = images / f"{key}{image_suffix}", labels / f"{key}{label_suffix}"
        encoding = spec["label_encoding"]
        if not label.is_file() and encoding == "cityscapes_train_ids":
            label = labels / f"{key}_gtFine_labelIds.png"
            encoding = "cityscapes_label_ids"
        if not image.is_file() or not label.is_file():
            missing = image if not image.is_file() else label
            raise FileNotFoundError(
                f"Missing evaluation file: {missing}. See the dataset preparation section in README.md"
            )
        result.append(Sample(key, image, label, encoding))
    return result


def transform_labels(mask, encoding):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError("Ground truth must be a two-dimensional integer label image")
    if encoding == "one_based_ignore_zero":
        output = np.full(mask.shape, 255, dtype=np.uint8)
        valid = (mask > 0) & (mask < 255)
        output[valid] = mask[valid] - 1
        return output
    if encoding == "cityscapes_label_ids":
        output = np.full(mask.shape, 255, dtype=np.uint8)
        for train_id, label_id in enumerate(CITY_LABEL_IDS):
            output[mask == label_id] = train_id
        return output
    if encoding not in ("zero_based", "cityscapes_train_ids"):
        raise ValueError(f"Unknown label encoding: {encoding}")
    return mask.astype(np.uint8)


def load_ground_truth(sample):
    with Image.open(sample.label) as image:
        return transform_labels(np.array(image), sample.label_encoding)
