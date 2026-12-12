#!/usr/bin/env python3
"""Run only the CoCo-SAM3 row of the eight-benchmark main table."""

import argparse
from pathlib import Path
import subprocess
import sys
from cocosam3.configuration import BENCHMARKS
from cocosam3.reporting import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--checkpoint", default="checkpoints/sam3.pt")
    parser.add_argument("--bpe")
    parser.add_argument("--work-dir", default="outputs/main_table")
    parser.add_argument("--datasets", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--visualize", type=int, default=0)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    for dataset in args.datasets:
        command = [sys.executable]
        if args.gpus > 1:
            command += [
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={args.gpus}",
            ]
        command += [
            "-m",
            "cocosam3.evaluation",
            "--dataset",
            dataset,
            "--data-root",
            args.data_root,
            "--checkpoint",
            args.checkpoint,
            "--work-dir",
            str(Path(args.work_dir) / dataset),
            "--visualize",
            str(args.visualize),
        ]
        if args.bpe:
            command += ["--bpe", args.bpe]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        if args.save_predictions:
            command.append("--save-predictions")
        subprocess.run(command, check=True)
    result = summarize(
        args.work_dir,
        args.work_dir,
        allow_partial=args.limit is not None or set(args.datasets) != set(BENCHMARKS),
    )
    print(
        f"Saved results to {Path(args.work_dir).resolve()}; complete eight-benchmark table: {result['complete']}"
    )


if __name__ == "__main__":
    main()
