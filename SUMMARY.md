# Project Summary – BenchHealth

## Table of Contents

1. [File Index](#1-file-index)
2. [What Was Done](#2-what-was-done)
3. [Rationale Behind Choices](#3-rationale-behind-choices)
4. [Findings](#4-findings)
5. [Figures](#5-figures)
6. [Potential Problems](#6-potential-problems)

---

## 1. File Index

| Path | Description |
|---|---|
| `data/README.md` | Sources and download notes for both datasets |
| `data/healthbench/` | Raw downloaded HealthBench JSONL files (main, hard, consensus) |
| `data/meddialog/processed_en/` | Raw downloaded MedDialog processed English split (train, val, test) |
| `case_level_data/meddialog/translate_meddialog.py` | Converts MedDialog splits into the common case-level format |
| `case_level_data/meddialog/meddialog_cases.jsonl` | Normalized MedDialog cases (603 rows) |
| `case_level_data/healthbench/translate_healthbench.py` | Converts HealthBench main eval into the common case-level format |
| `case_level_data/healthbench/healthbench_cases.jsonl` | Normalized HealthBench cases (5,000 rows) |
| `case_level_data/consolidate_case_level_data.py` | Merges both normalized datasets into one file with unique IDs |
| `case_level_data/consolidated_cases.jsonl` | Combined dataset (5,603 rows, unique case IDs 1–5,603) |
| `case_level_data/summarize_with_ollama.py` | Calls local Llama 3.1 via Ollama to generate summaries and inferred metadata |
| `case_level_data/consolidated_cases_with_summaries.jsonl` | Cases enriched with LLM-generated summaries (1,713 rows) |
| `case_level_data/prepare_embedding_dataset.py` | Produces the final embedding-ready dataset from the summarized cases |
| `case_level_data/final_embedding_dataset.jsonl` | Embedding-ready dataset (1,713 rows) with all required fields |
| `embedding_models/selected_embedding_models.md` | Rationale for the two selected embedding models |
| `embedding_models/generate_embeddings.py` | Generates embedding matrices using both selected models |
| `embedding_models/generated_embeddings/` | Six `.npy` embedding matrices (1,713 × 768 each), index file, and manifest |
| `embedding_models/visualize_embeddings.py` | Produces PCA and UMAP scatter plots from the embedding matrices |
| `embedding_models/visualizations/` | 12 PNG plots and 12 CSV coordinate files (PCA + UMAP × 2 models × 3 fields) |
| `SUMMARY.md` | This file |

---

## 2. What Was Done

### Task 1 – Download and Inspect Datasets

**HealthBench** was downloaded from Hugging Face (`openai/healthbench`). Three subsets are available:
- `main` (5,000 cases) – standard evaluation set
- `hard` (1,000 cases) – harder subset
- `consensus` (3,671 cases) – higher physician agreement subset

The `oss_meta_eval.jsonl` file (136 MB) is excluded from Git due to GitHub's 100 MB file limit.

**MedDialog** (processed English, `UCSD26/medical_dialog`) was downloaded from Hugging Face. It contains 603 cases split into train (482), validation (60), and test (61).

### Task 2 – Common Case-Level Format

A shared schema was defined for both datasets:

| Field | Description |
|---|---|
| `data_source` | `"HealthBench"` or `"MedDialog"` |
| `case_id` | Globally unique integer ID across both datasets |
| `source_subset` | Exact source, e.g. `healthbench_main`, `meddialog_train` |
| `patient_question` | Patient-side text extracted from the conversation |
| `raw_conversation` | Full original conversation |
| `metadata` | Dataset-provided attributes (turns, speaker counts, rubrics, etc.) |

Separate converter scripts were written for each dataset. A consolidation script merges them into one file with unique IDs (1–5,603).

### Task 3 – LLM Summaries and Inferred Metadata

For each case, a single structured prompt was sent to a local Llama 3.1 model via Ollama. The model returned a JSON object with:

- `conversation_summary` – one sentence capturing the clinical topic, patient intent, relevant context, and any safety-sensitive issue
- `inferred_metadata` – `clinical_topic`, `patient_intent`, `relevant_context`, `safety_sensitive_issue`, `risk_level`

LLM-generated fields are stored separately from the original dataset metadata. A partial run of 1,713 cases was completed.

### Task 4 – Embedding-Ready Dataset

The summarized cases were reformatted into a final embedding-ready JSONL with the fields: `data_source`, `case_id`, `patient_question`, `conversation_summary`, `available_metadata`, `inferred_metadata`, and an `embedding_text` helper with three text variants.

### Task 5 – Embedding Model Selection

Two local open-source models were selected:
- **General-purpose:** `BAAI/bge-base-en-v1.5`
- **Biomedical:** `NeuML/biomedbert-base-embeddings`

### Task 6 – Generate Embeddings

Embeddings were generated for three text fields using both models, producing six matrices of shape (1,713 × 768), normalized to unit length.

### Task 7 – Visualize Embedding Space

PCA and UMAP projections were computed for all six matrices and saved as scatter plots colored by `data_source` (HealthBench vs. MedDialog).

---

## 3. Rationale Behind Choices


### LLM for Summaries

`llama3.1:8b-instruct-q4_K_M` was used via Ollama because:
- It is free and runs fully locally with no API cost or data privacy concerns.
- The 8B instruct model reliably follows structured JSON output instructions.
- It is fast enough for batch processing on Apple Silicon (MPS acceleration).
- It was tested on a sample before the full run to confirm output quality.

### Embedding Models

`BAAI/bge-base-en-v1.5` was selected as the general-purpose model because it is one of the best-performing open-source English sentence embedding models (MTEB leaderboard), runs locally, and provides a strong semantic baseline.

`NeuML/biomedbert-base-embeddings` was selected as the biomedical model because it is fine-tuned on PubMed title-abstract pairs and consistently outperforms general-purpose models on medical NLP benchmarks. It allows a domain-specific comparison against the general BGE model.

---

## 4. Findings

### Dataset Composition

| Source | Cases |
|---|---|
| HealthBench main | 5,000 |
| MedDialog train | 482 |
| MedDialog validation | 60 |
| MedDialog test | 61 |
| **Total** | **5,603** |

### Conversation Turn Distribution

**MedDialog** (603 cases):

| Turns | Cases |
|---|---|
| 2 | 600 |
| 4 | 1 |
| 8 | 1 |
| 17 | 1 |

Nearly all MedDialog cases (600/603) are single-round patient–doctor exchanges.

**HealthBench** (5,000 cases):

| Turns | Cases |
|---|---|
| 1 | 2,915 |
| 3 | 959 |
| 5 | 644 |
| 7 | 269 |
| 9 | 144 |
| 11+ | 69 |

HealthBench has a wider distribution of conversation lengths, with many multi-turn cases.

### LLM-Generated Risk Level Distribution (1,713 summarized cases)

| Risk Level | Cases |
|---|---|
| moderate | 886 |
| high | 401 |
| low | 318 |
| unknown | 108 |

### Embeddings

Six matrices were generated, each of shape **(1,713 × 768)**, normalized to unit length:

| Model | Field |
|---|---|
| `BAAI/bge-base-en-v1.5` | `patient_question` |
| `BAAI/bge-base-en-v1.5` | `conversation_summary` |
| `BAAI/bge-base-en-v1.5` | `patient_question_plus_summary` |
| `NeuML/biomedbert-base-embeddings` | `patient_question` |
| `NeuML/biomedbert-base-embeddings` | `conversation_summary` |
| `NeuML/biomedbert-base-embeddings` | `patient_question_plus_summary` |

---

## 5. Figures

All figures are in `embedding_models/visualizations/`. Each subfolder contains a PCA and a UMAP plot (PNG) plus coordinate CSVs.

### General-Purpose Model (`BAAI/bge-base-en-v1.5`)

| Field | PCA | UMAP |
|---|---|---|
| `patient_question` | `general_bge_base_en_v1_5/patient_question/pca.png` | `general_bge_base_en_v1_5/patient_question/umap.png` |
| `conversation_summary` | `general_bge_base_en_v1_5/conversation_summary/pca.png` | `general_bge_base_en_v1_5/conversation_summary/umap.png` |
| `patient_question_plus_summary` | `general_bge_base_en_v1_5/patient_question_plus_summary/pca.png` | `general_bge_base_en_v1_5/patient_question_plus_summary/umap.png` |

### Biomedical Model (`NeuML/biomedbert-base-embeddings`)

| Field | PCA | UMAP |
|---|---|---|
| `patient_question` | `biomedical_biomedbert_base/patient_question/pca.png` | `biomedical_biomedbert_base/patient_question/umap.png` |
| `conversation_summary` | `biomedical_biomedbert_base/conversation_summary/pca.png` | `biomedical_biomedbert_base/conversation_summary/umap.png` |
| `patient_question_plus_summary` | `biomedical_biomedbert_base/patient_question_plus_summary/pca.png` | `biomedical_biomedbert_base/patient_question_plus_summary/umap.png` |

---

## 6. Potential Problems

- **Partial summaries.** Only 1,713 of 5,603 cases have LLM-generated summaries. The full run was stopped early. The summarization script is resumable and can be restarted to complete the remaining ~3,890 cases. This will take aproximatly 4 more hours to run. 


- **One HealthBench file excluded from Git.** `data/healthbench/2025-05-07-06-14-12_oss_meta_eval.jsonl` (136 MB) exceeds GitHub's 100 MB limit and is excluded from the repository. It can be re-downloaded from the Hugging Face dataset page.

- **LLM output quality is variable.** Llama 3.1 8B produces reasonable summaries but occasionally generates broad or vague `patient_intent` values. I woud recomend a non-free api: ChatGPT4, Sonnet 4.5.


- **Metadata coloring not yet explored.** Plots are currently colored only by `data_source`. Coloring by `risk_level`, `clinical_topic`, `source_subset`, or `number_of_turns` may reveal more interpretable patterns.
