#!/usr/bin/env python3
"""Translate processed MedDialog data into a common case-level JSONL format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT_DIR = Path("data/meddialog/processed_en")
DEFAULT_OUTPUT_PATH = Path("case_level_data/meddialog/meddialog_cases.jsonl")


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list of examples in {path}")

    return data


def speaker_counts(utterances: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}

    for utterance in utterances:
        speaker = "unknown"
        if isinstance(utterance, str) and ":" in utterance:
            speaker = utterance.split(":", 1)[0].strip().lower() or "unknown"
        counts[speaker] = counts.get(speaker, 0) + 1

    return counts


def patient_text_from_utterances(utterances: list[str], fallback: str) -> str:
    patient_turns: list[str] = []

    for utterance in utterances:
        if not isinstance(utterance, str):
            continue
        speaker, separator, content = utterance.partition(":")
        if separator and speaker.strip().lower() == "patient":
            patient_turns.append(content.strip())

    return "\n\n".join(patient_turns) if patient_turns else fallback


def normalize_example(
    *,
    example: dict[str, Any],
    case_id: int,
    split: str,
    source_path: Path,
    original_index: int,
) -> dict[str, Any]:
    utterances = example.get("utterances", [])
    if not isinstance(utterances, list):
        utterances = []

    original_description = example.get("description", "")
    if not isinstance(original_description, str):
        original_description = ""

    patient_question = patient_text_from_utterances(utterances, original_description)

    return {
        "data_source": "MedDialog",
        "case_id": case_id,
        "source_subset": f"meddialog_{split}",
        "patient_question": patient_question,
        "raw_conversation": utterances,
        "metadata": {
            "dataset_name": "UCSD26/medical_dialog",
            "dataset_variant": "processed.en",
            "language": "en",
            "split": split,
            "source_file": str(source_path),
            "original_index": original_index,
            "original_description": original_description,
            "number_of_turns": len(utterances),
            "speaker_counts": speaker_counts(utterances),
        },
    }


def translate_meddialog(input_dir: Path, output_path: Path) -> dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    case_id = 1
    counts_by_subset: dict[str, int] = {}

    with output_path.open("w", encoding="utf-8") as output_file:
        for split in ("train", "validation", "test"):
            source_path = input_dir / f"{split}.json"
            examples = load_json(source_path)
            source_subset = f"meddialog_{split}"
            counts_by_subset[source_subset] = len(examples)

            for original_index, example in enumerate(examples):
                normalized = normalize_example(
                    example=example,
                    case_id=case_id,
                    split=split,
                    source_path=source_path,
                    original_index=original_index,
                )
                output_file.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                case_id += 1

    return counts_by_subset


def main() -> None:
    # Define the command-line interface so the script can be reused with
    # different input or output paths later.
    parser = argparse.ArgumentParser(
        description="Convert processed MedDialog English splits into case-level JSONL."
    )
    # Folder that contains the original MedDialog train/validation/test JSON files.
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing train.json, validation.json, and test.json. Default: {DEFAULT_INPUT_DIR}",
    )
    # File where the normalized case-level JSONL records will be written.
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSONL path. Default: {DEFAULT_OUTPUT_PATH}",
    )
    args = parser.parse_args()

    # Run the actual translation and keep counts for each MedDialog split.
    counts_by_subset = translate_meddialog(args.input_dir, args.output)
    total = sum(counts_by_subset.values())

    # Print a small summary so we can confirm every source split was converted.
    print(f"Wrote {total} cases to {args.output}")
    for source_subset, count in counts_by_subset.items():
        print(f"{source_subset}: {count}")


if __name__ == "__main__":
    main()
