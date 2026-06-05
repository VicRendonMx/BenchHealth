#!/usr/bin/env python3
"""Generate embeddings for the final embedding-ready dataset."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


DEFAULT_INPUT_PATH = Path("case_level_data/final_embedding_dataset.jsonl")
DEFAULT_OUTPUT_DIR = Path("embedding_models/generated_embeddings")
TEXT_FIELDS = [
    "patient_question",
    "conversation_summary",
    "patient_question_plus_summary",
]
MODELS = {
    "general_bge_base_en_v1_5": "BAAI/bge-base-en-v1.5",
    "biomedical_biomedbert_base": "NeuML/biomedbert-base-embeddings",
}


def load_embedding_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error

            if not isinstance(record, dict):
                raise ValueError(f"Expected an object on line {line_number} of {path}")

            records.append(record)

    return records


def embedding_text(record: dict[str, Any], field_name: str) -> str:
    text_fields = record.get("embedding_text", {})
    if not isinstance(text_fields, dict):
        return ""
    return str(text_fields.get(field_name, "")).strip()


def text_is_nonempty(text: str) -> bool:
    return bool(re.search(r"\S", text))


def choose_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def write_index(records: list[dict[str, Any]], output_dir: Path) -> None:
    index_path = output_dir / "embedding_index.jsonl"
    with index_path.open("w", encoding="utf-8") as output_file:
        for row_index, record in enumerate(records):
            output_file.write(
                json.dumps(
                    {
                        "row_index": row_index,
                        "case_id": record.get("case_id"),
                        "data_source": record.get("data_source"),
                        "source_subset": record.get("source_subset"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def encode_field(
    *,
    model: SentenceTransformer,
    records: list[dict[str, Any]],
    field_name: str,
    batch_size: int,
) -> np.ndarray:
    texts = [embedding_text(record, field_name) for record in records]
    texts = [text if text_is_nonempty(text) else " " for text in texts]

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return embeddings.astype(np.float32)


def generate_embeddings(input_path: Path, output_dir: Path, batch_size: int) -> dict[str, Any]:
    records = load_embedding_records(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_index(records, output_dir)

    manifest: dict[str, Any] = {
        "input_path": str(input_path),
        "record_count": len(records),
        "text_fields": TEXT_FIELDS,
        "models": {},
    }

    device = choose_device()

    for model_key, model_name in MODELS.items():
        print(f"Loading {model_name} on {device}")
        model = SentenceTransformer(model_name, device=device)
        model_output_dir = output_dir / model_key
        model_output_dir.mkdir(parents=True, exist_ok=True)

        manifest["models"][model_key] = {
            "model_name": model_name,
            "device": device,
            "fields": {},
        }

        for field_name in TEXT_FIELDS:
            print(f"Encoding {field_name} with {model_name}")
            embeddings = encode_field(
                model=model,
                records=records,
                field_name=field_name,
                batch_size=batch_size,
            )

            output_path = model_output_dir / f"{field_name}.npy"
            np.save(output_path, embeddings)

            manifest["models"][model_key]["fields"][field_name] = {
                "path": str(output_path),
                "shape": list(embeddings.shape),
                "dtype": str(embeddings.dtype),
                "normalized": True,
            }

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as output_file:
        json.dump(manifest, output_file, ensure_ascii=False, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate patient question and summary embeddings with selected models."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    manifest = generate_embeddings(args.input, args.output_dir, args.batch_size)
    print(f"Wrote embeddings for {manifest['record_count']} records to {args.output_dir}")


if __name__ == "__main__":
    main()
