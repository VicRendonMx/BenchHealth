#!/usr/bin/env python3
"""Prepare the summarized case-level data for text embedding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT_PATH = Path("case_level_data/consolidated_cases_with_summaries.jsonl")
DEFAULT_OUTPUT_PATH = Path("case_level_data/final_embedding_dataset.jsonl")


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


def make_embedding_record(row: dict[str, Any]) -> dict[str, Any]:
    patient_question = str(row.get("patient_question", "")).strip()
    conversation_summary = str(row.get("conversation_summary", "")).strip()
    available_metadata = row.get("metadata", {})
    inferred_metadata = row.get("inferred_metadata", {})

    if not isinstance(available_metadata, dict):
        available_metadata = {}
    if not isinstance(inferred_metadata, dict):
        inferred_metadata = {}

    return {
        "data_source": row.get("data_source"),
        "case_id": row.get("case_id"),
        "source_subset": row.get("source_subset"),
        "patient_question": patient_question,
        "conversation_summary": conversation_summary,
        "available_metadata": available_metadata,
        "inferred_metadata": inferred_metadata,
        "embedding_text": {
            "patient_question": patient_question,
            "conversation_summary": conversation_summary,
            "patient_question_plus_summary": "\n\n".join(
                part for part in (patient_question, conversation_summary) if part
            ),
        },
    }


def prepare_embedding_dataset(input_path: Path, output_path: Path) -> int:
    rows = iter_jsonl(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            record = make_embedding_record(row)
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the final embedding-ready dataset from summarized case-level data."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    total = prepare_embedding_dataset(args.input, args.output)
    print(f"Wrote {total} embedding-ready records to {args.output}")


if __name__ == "__main__":
    main()
