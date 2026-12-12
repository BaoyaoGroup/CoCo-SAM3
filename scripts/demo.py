#!/usr/bin/env python3
"""Segment one image with a benchmark vocabulary; ground truth is unnecessary."""

import argparse
from pathlib import Path
from PIL import Image
from cocosam3.configuration import BENCHMARKS, load_config
from cocosam3.visualization import save_panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--dataset", choices=BENCHMARKS, default="voc20")
    parser.add_argument("--checkpoint", default="checkpoints/sam3.pt")
    parser.add_argument("--bpe")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="outputs/demo")
    args = parser.parse_args()
    from cocosam3.model import CoCoSAM3

    cfg = load_config(args.dataset)
    model = CoCoSAM3(
        name_path=cfg["vocabulary"],
        checkpoint_path=args.checkpoint,
        bpe_path=args.bpe,
        device=args.device,
        **cfg["model"]
    )
    image = Image.open(args.image).convert("RGB")
    prediction = model.predict(image)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prediction).save(output / "prediction.png")
    save_panel(image, prediction, cfg, output / "visualization.png")
    print(output.resolve())


if __name__ == "__main__":
    main()
