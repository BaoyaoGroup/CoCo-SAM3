"""Collect measured metrics in paper order, without filling missing results."""

import argparse
import csv
import json
from pathlib import Path
from .configuration import BENCHMARKS, load_config


def summarize(work_dir, output, allow_partial=False):
    rows = {}
    missing = []
    for dataset in BENCHMARKS:
        path = Path(work_dir) / dataset / "metrics.json"
        if not path.is_file():
            missing.append(dataset)
            continue
        row = json.loads(path.read_text())
        if (
            row.get("kind") != "evaluated"
            or row.get("model") != "CoCo-SAM3"
            or row.get("dataset") != dataset
        ):
            raise ValueError(f"Unexpected evaluation record: {path}")
        if (
            row.get("complete")
            and row.get("processed_images") != load_config(dataset)["expected_images"]
        ):
            raise ValueError(f"Incorrect full-evaluation image count: {path}")
        if row.get("mIoU") is None or not 0 <= row["mIoU"] <= 100:
            raise ValueError(f"Invalid mIoU in {path}")
        rows[dataset] = row
    incomplete = [name for name, row in rows.items() if not row.get("complete")]
    if (missing or incomplete) and not allow_partial:
        raise ValueError(
            f"A complete main table needs all eight full evaluations. Missing: {missing}; partial: {incomplete}"
        )
    complete = not missing and not incomplete
    result = {
        "model": "CoCo-SAM3",
        "kind": "evaluated",
        "complete": complete,
        "values": {
            name: rows[name]["mIoU"] if name in rows else None for name in BENCHMARKS
        },
        "average": (
            sum(rows[name]["mIoU"] for name in BENCHMARKS) / 8 if complete else None
        ),
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "main_table.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "main_table.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Model",
                *[load_config(name)["display_name"] for name in BENCHMARKS],
                "Avg.",
            ]
        )
        writer.writerow(
            [
                "CoCo-SAM3",
                *[
                    (
                        ""
                        if result["values"][name] is None
                        else f"{result['values'][name]:.2f}"
                    )
                    for name in BENCHMARKS
                ],
                "" if result["average"] is None else f"{result['average']:.2f}",
            ]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="outputs/main_table")
    parser.add_argument("--output")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    result = summarize(args.work_dir, args.output or args.work_dir, args.allow_partial)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
