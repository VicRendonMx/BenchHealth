# Notes and Questions for Mei

## Questions

1. For MedDialog, should I use the processed English split from Hugging Face, or do you want the full raw English/Chinese MedDialog corpus from the original Google Drive release?

2. For the standardized one-sentence summaries and inferred metadata, do you prefer a specific LLM/model, or is a free local/open-source model acceptable?

## Models Used or Selected

### LLM for Summaries

Model used for the current summary subset:

`llama3.1:8b-instruct-q4_K_M`

How it was run:

- Provider/runtime: Ollama
- Type: free local/open-source model
- Used for: one-sentence `conversation_summary` and `inferred_metadata`
- Current summarized subset: 1,713 cases

### Embedding Models Selected

General-purpose embedding model:

`BAAI/bge-base-en-v1.5`

Biomedical embedding model:

`NeuML/biomedbert-base-embeddings`

Planned embedding fields:

- `patient_question`
- `conversation_summary`
- `patient_question_plus_summary`
