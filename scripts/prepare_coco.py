#!/usr/bin/env python3
"""Convert raw COCO-Stuff 164K PNGs to the two evaluation label spaces."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from cocosam3.configuration import CONFIG_ROOT


def convert_mask(raw, mapping, objects=False):
    # The with-background protocol treats all non-object / void pixels as background.
    output = np.full(raw.shape, 0 if objects else 255, dtype=np.uint8)
    for source, target in mapping.items():
        value = (target + 1 if source <= 90 else 0) if objects else target
        output[raw == source] = value
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations", required=True, help="Raw annotations/val2017 directory"
    )
    parser.add_argument(
        "--output", help="Output directory; defaults to the annotation directory"
    )
    args = parser.parse_args()
    source = Path(args.annotations)
    output = Path(args.output) if args.output else source
    output.mkdir(parents=True, exist_ok=True)
    mapping = {
        int(k): int(v)
        for k, v in json.loads(
            (CONFIG_ROOT / "coco_stuff_id_map.json").read_text()
        ).items()
    }
    masks = sorted(
        p
        for p in source.glob("*.png")
        if not p.stem.endswith(("_labelTrainIds", "_instanceTrainIds"))
    )
    if not masks:
        raise ValueError(f"No raw annotation PNGs in {source}")
    for mask_path in masks:
        raw = np.array(Image.open(mask_path))
        if raw.ndim != 2:
            raise ValueError(f"Expected a single-channel label image: {mask_path}")
        for objects, suffix in [(False, "_labelTrainIds"), (True, "_instanceTrainIds")]:
            path = output / f"{mask_path.stem}{suffix}.png"
            if path.exists():
                raise FileExistsError(
                    f"Refusing to replace an existing converted label: {path}"
                )
            Image.fromarray(convert_mask(raw, mapping, objects)).save(path)
    print(f"Created both evaluation label spaces for {len(masks)} masks in {output}")


if __name__ == "__main__":
    main()
