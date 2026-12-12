"""Single-image streaming evaluation, optionally launched with torchrun."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .configuration import BENCHMARKS, load_config
from .datasets import discover_samples, load_ground_truth
from .metrics import IoUMetric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", choices=BENCHMARKS)
    group.add_argument(
        "--config", help="Custom benchmark JSON, with vocabulary relative to that JSON"
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="Parent containing VOCdevkit/, cityscapes/, ade/, and coco_stuff164k/",
    )
    parser.add_argument("--checkpoint", default="checkpoints/sam3.pt")
    parser.add_argument(
        "--bpe", help="SAM3 tokenizer asset; otherwise use the installed SAM3 package"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--work-dir")
    parser.add_argument(
        "--limit",
        type=int,
        help="Smoke test only; partial evaluations never count as a complete table",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Permit a nonstandard dataset size and mark the result partial",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check paths, split size and vocabulary without loading SAM3",
    )
    parser.add_argument(
        "--predictions",
        help="Evaluate previously saved train-ID PNGs instead of running SAM3",
    )
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument(
        "--visualize",
        type=int,
        default=0,
        help="Save panels for the first N evaluation images",
    )
    parser.add_argument("--log-interval", type=int, default=20)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.visualize < 0 or args.log_interval < 1:
        parser.error("--visualize must be nonnegative and --log-interval positive")
    cfg = load_config(args.dataset, args.config)
    samples = discover_samples(cfg, args.data_root)
    discovered = len(samples)
    if discovered != cfg["expected_images"] and not (args.allow_partial or args.limit):
        raise ValueError(
            f"Discovered {discovered} images; standard {cfg['display_name']} has {cfg['expected_images']}. Pass --allow-partial only for an intentionally partial dataset."
        )
    if args.check_only:
        print(
            json.dumps(
                {
                    "dataset": cfg["name"],
                    "images": discovered,
                    "expected_images": cfg["expected_images"],
                    "classes": cfg["num_classes"],
                    "vocabulary_sha256": cfg["vocabulary_sha256"],
                    "paths_valid": True,
                },
                indent=2,
            )
        )
        return
    if args.limit:
        samples = samples[: args.limit]
    rank, world = int(os.environ.get("RANK", "0")), int(
        os.environ.get("WORLD_SIZE", "1")
    )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world > 1
    torch = dist = None
    if distributed or args.predictions is None:
        import torch
        import torch.distributed as dist

        if args.device.startswith("cuda"):
            torch.cuda.set_device(
                local_rank if distributed else torch.device(args.device).index or 0
            )
            if distributed:
                args.device = f"cuda:{local_rank}"
        if distributed:
            dist.init_process_group(
                backend="nccl" if args.device.startswith("cuda") else "gloo"
            )
        torch.manual_seed(0)
    work = Path(args.work_dir or f"outputs/{cfg['name']}")
    work.mkdir(parents=True, exist_ok=True)
    metric = IoUMetric(cfg["num_classes"])
    model = None
    if args.predictions is None:
        from .model import CoCoSAM3

        model = CoCoSAM3(
            name_path=cfg["vocabulary"],
            checkpoint_path=args.checkpoint,
            bpe_path=args.bpe,
            device=args.device,
            **cfg["model"],
        )
        model.eval()
    started = time.perf_counter()
    processed = 0
    try:
        for global_index in range(rank, len(samples), world):
            sample = samples[global_index]
            target = load_ground_truth(sample)
            with Image.open(sample.image) as input_image:
                image = input_image.convert("RGB")
            if args.predictions:
                prediction_path = Path(args.predictions) / f"{sample.key}.png"
                with Image.open(prediction_path) as mask:
                    prediction = np.array(mask)
            else:
                prediction = model.predict(image)
            metric.update(prediction, target)
            if args.save_predictions:
                output = work / "predictions" / f"{sample.key}.png"
                output.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(prediction.astype(np.uint8)).save(output)
            if global_index < args.visualize:
                from .visualization import save_panel

                save_panel(
                    image,
                    prediction,
                    cfg,
                    work / "visualizations" / f"{sample.key}.png",
                    target=target,
                )
            processed += 1
            if processed % args.log_interval == 0:
                print(
                    f"[{cfg['display_name']} rank {rank}] {processed}/{len(samples[rank::world])} images",
                    flush=True,
                )
        if distributed:
            collective_device = args.device if args.device.startswith("cuda") else "cpu"
            confusion = torch.as_tensor(metric.confusion, device=collective_device)
            count = torch.tensor(processed, device=collective_device, dtype=torch.long)
            dist.all_reduce(confusion)
            dist.all_reduce(count)
            metric.confusion = confusion.cpu().numpy()
            processed = int(count.item())
        if rank == 0:
            result = {
                "model": "CoCo-SAM3",
                "dataset": cfg["name"],
                "display_name": cfg["display_name"],
                "kind": "evaluated",
                "metric": "mIoU_percent",
                "processed_images": processed,
                "expected_images": cfg["expected_images"],
                "discovered_images": discovered,
                "complete": processed == discovered == cfg["expected_images"],
                "seconds": time.perf_counter() - started,
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "world_size": world,
                "mode": "saved_prediction_pngs" if args.predictions else "inference",
                "config": cfg,
                "device": args.device,
            }
            result.update(metric.compute(cfg["class_names"]))
            if not args.predictions:
                checkpoint = Path(args.checkpoint).expanduser().resolve()
                result["checkpoint"] = {
                    "filename": checkpoint.name,
                    "bytes": checkpoint.stat().st_size,
                }
                result["torch_version"] = importlib.metadata.version("torch")
            np.save(work / "confusion.npy", metric.confusion)
            temporary = work / "metrics.json.tmp"
            temporary.write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            temporary.replace(work / "metrics.json")
            print(
                json.dumps(
                    {
                        k: result[k]
                        for k in (
                            "dataset",
                            "processed_images",
                            "complete",
                            "mIoU",
                            "mAcc",
                            "aAcc",
                        )
                    },
                    indent=2,
                ),
                flush=True,
            )
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
