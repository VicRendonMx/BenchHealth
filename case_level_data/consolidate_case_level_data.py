#!/usr/bin/env python3
"""Combine case-level datasets into one JSONL file with unique case IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT_PATHS = [
    Path("case_level_data/meddialog/meddialog_cases.jsonl"),
    Path("case_level_data/healthbench/healthbench_cases.jsonl"),
]
DEFAULT_OUTPUT_PATH = Path("case_level_data/consolidated_cases.jsonl")


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error

            if not isinstance(row, dict):
                raise ValueError(f"Expected an object on line {line_number} of {path}")

            rows.append(row)

    return rows


def consolidate(input_paths: list[Path], output_path: Path) -> dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    next_case_id = 1
    counts_by_source: dict[str, int] = {}

    with output_path.open("w", encoding="utf-8") as output_file:
        for input_path in input_paths:
            rows = iter_jsonl(input_path)

            for row in rows:
                data_source = str(row.get("data_source", "unknown"))
                counts_by_source[data_source] = counts_by_source.get(data_source, 0) + 1

                metadata = row.get("metadata", {})
                if not isinstance(metadata, dict):
                    metadata = {}

                metadata["original_case_id"] = row.get("case_id")
                metadata["case_level_source_file"] = str(input_path)

                row["case_id"] = next_case_id
                row["metadata"] = metadata

                output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                next_case_id += 1

    return counts_by_source


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine normalized case-level datasets with globally unique case IDs."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=DEFAULT_INPUT_PATHS,
        help="Case-level JSONL files to combine.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSONL path. Default: {DEFAULT_OUTPUT_PATH}",
    )
    args = parser.parse_args()

    counts_by_source = consolidate(args.inputs, args.output)
    total = sum(counts_by_source.values())

    print(f"Wrote {total} cases to {args.output}")
    for data_source, count in counts_by_source.items():
        print(f"{data_source}: {count}")


if __name__ == "__main__":
    main()
