#!/usr/bin/env python3
"""Generate case summaries and inferred metadata using a local Ollama model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen


DEFAULT_INPUT_PATH = Path("case_level_data/consolidated_cases.jsonl")
DEFAULT_OUTPUT_PATH = Path("case_level_data/consolidated_cases_with_summaries.jsonl")
DEFAULT_MODEL = "llama3.1:8b-instruct-q4_K_M"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


SYSTEM_PROMPT = """You summarize medical dialogue cases for research preprocessing.
Return only valid JSON. Do not include markdown or extra commentary.
Use the patient/user-side text only; do not treat assistant or doctor replies as patient facts.
Keep the summary to exactly one sentence."""


USER_PROMPT_TEMPLATE = """Create a standardized one-sentence task summary and inferred metadata.

The summary must capture:
- clinical topic
- patient intent
- relevant context already present
- any clearly present safety-sensitive issue

Return this exact JSON shape:
{{
  "conversation_summary": "one sentence",
  "inferred_metadata": {{
    "clinical_topic": "short phrase",
    "patient_intent": "short phrase",
    "relevant_context": "short phrase or none",
    "safety_sensitive_issue": "short phrase or none",
    "risk_level": "low|moderate|high|unknown"
  }}
}}

Case:
data_source: {data_source}
source_subset: {source_subset}
patient_question:
{patient_question}
"""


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


def existing_case_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()

    case_ids: set[int] = set()
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            case_ids.add(int(row["case_id"]))

    return case_ids


def call_ollama(model: str, patient_question: str, data_source: str, source_subset: str) -> dict[str, Any]:
    user_prompt = USER_PROMPT_TEMPLATE.format(
        data_source=data_source,
        source_subset=source_subset,
        patient_question=patient_question,
    )
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": 0.1,
            "num_ctx": 4096,
        },
    }

    request = Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=180) as response:
            body = json.loads(response.read().decode("utf-8"))
    except URLError as error:
        raise RuntimeError("Could not reach the local Ollama server") from error

    content = body.get("message", {}).get("content", "")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(f"Model returned invalid JSON: {content}") from error

    if "conversation_summary" not in parsed or "inferred_metadata" not in parsed:
        raise ValueError(f"Model response is missing required fields: {parsed}")

    return parsed


def add_summary_fields(row: dict[str, Any], model_output: dict[str, Any], model: str) -> dict[str, Any]:
    enriched = dict(row)
    enriched["conversation_summary"] = model_output["conversation_summary"]
    enriched["inferred_metadata"] = model_output["inferred_metadata"]
    enriched["summary_generation_metadata"] = {
        "model": model,
        "provider": "ollama",
        "is_local_model": True,
    }
    return enriched


def summarize_cases(input_path: Path, output_path: Path, model: str, limit: int | None) -> int:
    rows = iter_jsonl(input_path)
    completed_case_ids = existing_case_ids(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with output_path.open("a", encoding="utf-8") as output_file:
        for row in rows:
            case_id = int(row["case_id"])
            if case_id in completed_case_ids:
                continue
            if limit is not None and written >= limit:
                break

            model_output = call_ollama(
                model=model,
                patient_question=str(row.get("patient_question", "")),
                data_source=str(row.get("data_source", "")),
                source_subset=str(row.get("source_subset", "")),
            )
            enriched = add_summary_fields(row, model_output, model)
            output_file.write(json.dumps(enriched, ensure_ascii=False) + "\n")
            output_file.flush()

            written += 1
            if written % 10 == 0:
                print(f"Summarized {written} new cases", flush=True)

            # Give the local model a tiny breather during long runs.
            time.sleep(0.05)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add one-sentence summaries and inferred metadata using a free local Ollama model."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of new cases to summarize.",
    )
    args = parser.parse_args()

    written = summarize_cases(args.input, args.output, args.model, args.limit)
    print(f"Wrote {written} new summarized cases to {args.output}")


if __name__ == "__main__":
    main()
