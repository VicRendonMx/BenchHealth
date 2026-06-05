#!/usr/bin/env python3
"""Translate HealthBench main eval data into a common case-level JSONL format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT_PATH = Path("data/healthbench/2025-05-07-06-14-12_oss_eval.jsonl")
DEFAULT_OUTPUT_PATH = Path("case_level_data/healthbench/healthbench_cases.jsonl")


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error

            if not isinstance(example, dict):
                raise ValueError(f"Expected an object on line {line_number} of {path}")

            examples.append(example)

    return examples


def role_counts(prompt: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}

    for message in prompt:
        role = str(message.get("role", "unknown")).strip().lower() or "unknown"
        counts[role] = counts.get(role, 0) + 1

    return counts


def patient_question_from_prompt(prompt: list[dict[str, Any]]) -> str:
    user_messages = [
        str(message.get("content", "")).strip()
        for message in prompt
        if str(message.get("role", "")).lower() == "user"
        and str(message.get("content", "")).strip()
    ]

    return "\n\n".join(user_messages)


def metadata_from_example(
    *,
    example: dict[str, Any],
    source_path: Path,
    original_index: int,
    prompt: list[dict[str, Any]],
) -> dict[str, Any]:
    metadata = {
        "dataset_name": "openai/healthbench",
        "dataset_variant": "main_eval",
        "language": "en",
        "source_file": str(source_path),
        "original_index": original_index,
        "prompt_id": example.get("prompt_id"),
        "example_tags": example.get("example_tags", []),
        "number_of_turns": len(prompt),
        "role_counts": role_counts(prompt),
        "rubrics": example.get("rubrics", []),
        "ideal_completions_data": example.get("ideal_completions_data"),
        "canary": example.get("canary"),
    }

    return metadata


def normalize_example(
    *,
    example: dict[str, Any],
    case_id: int,
    source_path: Path,
    original_index: int,
) -> dict[str, Any]:
    prompt = example.get("prompt", [])
    if not isinstance(prompt, list):
        prompt = []

    prompt_messages = [
        message for message in prompt if isinstance(message, dict)
    ]

    return {
        "data_source": "HealthBench",
        "case_id": case_id,
        "source_subset": "healthbench_main",
        "patient_question": patient_question_from_prompt(prompt_messages),
        "raw_conversation": prompt_messages,
        "metadata": metadata_from_example(
            example=example,
            source_path=source_path,
            original_index=original_index,
            prompt=prompt_messages,
        ),
    }


def translate_healthbench(input_path: Path, output_path: Path) -> int:
    examples = iter_jsonl(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        for original_index, example in enumerate(examples):
            normalized = normalize_example(
                example=example,
                case_id=original_index + 1,
                source_path=input_path,
                original_index=original_index,
            )
            output_file.write(json.dumps(normalized, ensure_ascii=False) + "\n")

    return len(examples)


def main() -> None:
    # Define input/output arguments so the same script can be reused if we later
    # decide to translate a different HealthBench subset.
    parser = argparse.ArgumentParser(
        description="Convert the HealthBench main eval JSONL into case-level JSONL."
    )
    # HealthBench source JSONL file to translate.
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"HealthBench JSONL input path. Default: {DEFAULT_INPUT_PATH}",
    )
    # File where normalized case-level JSONL records will be written.
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSONL path. Default: {DEFAULT_OUTPUT_PATH}",
    )
    args = parser.parse_args()

    # Run the conversion and report the number of examples converted.
    total = translate_healthbench(args.input, args.output)
    print(f"Wrote {total} cases to {args.output}")
    print("healthbench_main:", total)


if __name__ == "__main__":
    main()
