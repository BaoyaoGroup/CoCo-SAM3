"""Color masks and image/prediction/ground-truth panels without a GUI."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .configuration import BENCHMARKS, load_config
from .datasets import transform_labels

CITY_PALETTE = [
    (128, 64, 128),
    (244, 35, 232),
    (70, 70, 70),
    (102, 102, 156),
    (190, 153, 153),
    (153, 153, 153),
    (250, 170, 30),
    (220, 220, 0),
    (107, 142, 35),
    (152, 251, 152),
    (70, 130, 180),
    (220, 20, 60),
    (255, 0, 0),
    (0, 0, 142),
    (0, 0, 70),
    (0, 60, 100),
    (0, 80, 100),
    (0, 0, 230),
    (119, 11, 32),
]


def palette_for(dataset, count):
    if dataset == "city":
        return np.array(CITY_PALETTE, dtype=np.uint8)
    colors = []
    for label in range(count):
        value = label if dataset in ("voc21", "context60", "coco_object") else label + 1
        r = g = b = 0
        for bit in range(8):
            r |= ((value >> 0) & 1) << (7 - bit)
            g |= ((value >> 1) & 1) << (7 - bit)
            b |= ((value >> 2) & 1) << (7 - bit)
            value >>= 3
        colors.append((r, g, b))
    return np.array(colors, dtype=np.uint8)


def colorize(mask, palette):
    mask = np.asarray(mask)
    if np.any((mask != 255) & ((mask < 0) | (mask >= len(palette)))):
        raise ValueError("Visualization label IDs do not match the selected dataset")
    result = np.full((*mask.shape, 3), 180, dtype=np.uint8)
    valid = mask != 255
    result[valid] = palette[mask[valid]]
    return Image.fromarray(result)


def save_panel(image, prediction, cfg, output, target=None, alpha=0.55, max_width=1600):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    image = image.convert("RGB")
    if np.asarray(prediction).shape != (image.height, image.width):
        raise ValueError("Image and prediction dimensions differ")
    palette = palette_for(cfg["name"], cfg["num_classes"])
    panels = [
        ("Image", image),
        ("CoCo-SAM3", Image.blend(image, colorize(prediction, palette), alpha)),
    ]
    if target is not None:
        panels.append(
            ("Ground truth", Image.blend(image, colorize(target, palette), alpha))
        )
    width = min(image.width, max_width // len(panels))
    height = max(1, round(image.height * width / image.width))
    present = sorted(int(x) for x in np.unique(prediction) if x != 255)
    legend_rows = (len(present) + 2) // 3
    canvas = Image.new(
        "RGB", (width * len(panels), height + 35 + 22 * legend_rows), "white"
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for i, (title, panel) in enumerate(panels):
        canvas.paste(
            panel.resize((width, height), Image.Resampling.LANCZOS), (i * width, 28)
        )
        draw.text((i * width + 8, 5), title, fill="black", font=font)
    for i, class_id in enumerate(present):
        x = i % 3 * canvas.width // 3 + 8
        y = height + 35 + i // 3 * 22
        draw.rectangle((x, y + 2, x + 13, y + 15), fill=tuple(palette[class_id]))
        draw.text((x + 20, y), cfg["class_names"][class_id], fill="black", font=font)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize CoCo-SAM3 train-ID prediction PNGs"
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--dataset", choices=BENCHMARKS, required=True)
    parser.add_argument("--ground-truth")
    parser.add_argument(
        "--gt-encoding",
        choices=(
            "zero_based",
            "one_based_ignore_zero",
            "cityscapes_train_ids",
            "cityscapes_label_ids",
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--alpha", type=float, default=0.55)
    args = parser.parse_args()
    cfg = load_config(args.dataset)
    target = None
    if args.ground_truth:
        target = transform_labels(
            np.array(Image.open(args.ground_truth)),
            args.gt_encoding or cfg["data"]["label_encoding"],
        )
    save_panel(
        Image.open(args.image),
        np.array(Image.open(args.prediction)),
        cfg,
        args.output,
        target=target,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
