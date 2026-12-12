"""The eight main-table protocols and their fixed expression vocabularies."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

BENCHMARKS = (
    "voc21",
    "context60",
    "coco_object",
    "voc20",
    "context59",
    "coco_stuff",
    "city",
    "ade",
)
CONFIG_ROOT = Path(__file__).resolve().parent / "configs"


def load_config(dataset=None, path=None):
    if path is None:
        if dataset not in BENCHMARKS:
            raise ValueError(f"Choose one of {', '.join(BENCHMARKS)}")
        path = CONFIG_ROOT / f"{dataset}.json"
    path = Path(path).expanduser().resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg = deepcopy(cfg)
    vocab = Path(cfg["vocabulary"])
    if not vocab.is_absolute():
        vocab = path.parent / vocab
    cfg["vocabulary"] = str(vocab.resolve())
    groups = [
        line.strip()
        for line in vocab.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(groups) != cfg["num_classes"]:
        raise ValueError(
            f"{path}: vocabulary has {len(groups)} classes, expected {cfg['num_classes']}"
        )
    cfg["class_names"] = [
        line.replace(";", ",").split(",")[0].strip() for line in groups
    ]
    cfg["vocabulary_sha256"] = hashlib.sha256(vocab.read_bytes()).hexdigest()
    return cfg
