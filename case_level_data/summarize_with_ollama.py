#!/usr/bin/env python3
"""Generate case summaries and inferred metadata via a pluggable LLM provider.

Quick start
-----------
# Default: local Ollama (free, no API key needed)
python case_level_data/summarize_with_ollama.py

# OpenAI (requires OPENAI_API_KEY env var)
python case_level_data/summarize_with_ollama.py --provider openai --model gpt-4o-mini

# Any OpenAI-compatible endpoint (e.g. Together AI)
python case_level_data/summarize_with_ollama.py \\
    --provider openai \\
    --model meta-llama/Llama-3-8b-chat-hf \\
    --base-url https://api.together.xyz/v1

Swapping the LLM
----------------
Pass ``--provider <name>`` on the command line.  To add a new backend, create
a subclass of ``llm_providers.LLMProvider`` in the ``llm_providers/`` package
and register it in ``llm_providers/factory.py``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from llm_providers import LLMProvider, get_provider


DEFAULT_INPUT_PATH = Path("case_level_data/consolidated_cases.jsonl")
DEFAULT_OUTPUT_PATH = Path("case_level_data/consolidated_cases_with_summaries.jsonl")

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


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Prompt + response parsing (provider-agnostic)
# ---------------------------------------------------------------------------

def build_messages(row: dict[str, Any]) -> list:
    from llm_providers.base import Message
    user_prompt = USER_PROMPT_TEMPLATE.format(
        data_source=row.get("data_source", ""),
        source_subset=row.get("source_subset", ""),
        patient_question=row.get("patient_question", ""),
    )
    return [
        Message(role="system", content=SYSTEM_PROMPT),
        Message(role="user", content=user_prompt),
    ]


def parse_response(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"Model returned invalid JSON: {raw}") from error

    if "conversation_summary" not in parsed or "inferred_metadata" not in parsed:
        raise ValueError(f"Model response is missing required fields: {parsed}")

    return parsed


def enrich_row(
    row: dict[str, Any],
    model_output: dict[str, Any],
    provider: LLMProvider,
) -> dict[str, Any]:
    enriched = dict(row)
    enriched["conversation_summary"] = model_output["conversation_summary"]
    enriched["inferred_metadata"] = model_output["inferred_metadata"]
    enriched["summary_generation_metadata"] = {
        "model": provider.model_name,
        "provider": provider.provider_name,
        "is_local_model": provider.is_local,
    }
    return enriched


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def summarize_cases(
    input_path: Path,
    output_path: Path,
    provider: LLMProvider,
    limit: int | None,
) -> int:
    rows = iter_jsonl(input_path)
    completed_ids = existing_case_ids(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with output_path.open("a", encoding="utf-8") as out:
        for row in rows:
            case_id = int(row["case_id"])
            if case_id in completed_ids:
                continue
            if limit is not None and written >= limit:
                break

            messages = build_messages(row)
            raw = provider.chat(messages)
            model_output = parse_response(raw)
            enriched = enrich_row(row, model_output, provider)

            out.write(json.dumps(enriched, ensure_ascii=False) + "\n")
            out.flush()

            written += 1
            if written % 10 == 0:
                print(f"Summarized {written} new cases", flush=True)

            time.sleep(0.05)

    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add one-sentence summaries and inferred metadata to case-level data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # local Ollama (default)\n"
            "  python summarize_with_ollama.py\n\n"
            "  # OpenAI\n"
            "  python summarize_with_ollama.py --provider openai --model gpt-4o-mini\n\n"
            "  # OpenAI-compatible endpoint\n"
            "  python summarize_with_ollama.py --provider openai \\\n"
            "      --model meta-llama/Llama-3-8b-chat-hf \\\n"
            "      --base-url https://api.together.xyz/v1"
        ),
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--provider",
        default="ollama",
        help='LLM backend to use. One of: "ollama", "openai". (default: ollama)',
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model identifier for the chosen provider. Uses the provider default when omitted.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        dest="base_url",
        help="Override the API base URL (useful for OpenAI-compatible endpoints).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of new cases to summarize in this run.",
    )
    args = parser.parse_args()

    kwargs: dict[str, Any] = {}
    if args.base_url:
        kwargs["base_url"] = args.base_url

    provider = get_provider(args.provider, model=args.model, **kwargs)
    print(f"Provider : {provider.provider_name}")
    print(f"Model    : {provider.model_name}")
    print(f"Local    : {provider.is_local}")

    written = summarize_cases(args.input, args.output, provider, args.limit)
    print(f"Wrote {written} new summarized cases to {args.output}")


if __name__ == "__main__":
    main()
