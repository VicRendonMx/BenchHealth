# Selected Embedding Models

Task 5 asks for a small set of embedding models: one general-purpose sentence embedding model and one biomedical domain-specific model.

## Selected Models

### General-Purpose Model

Model: `BAAI/bge-base-en-v1.5`

Reason for selection:
- General English sentence embedding model suitable for semantic search, clustering, and similarity analysis.
- Produces 768-dimensional embeddings.
- Supports local use through `sentence-transformers` or `FlagEmbedding`.
- Strong baseline for comparing HealthBench and MedDialog in a shared semantic space.

Use for:
- `patient_question`
- `conversation_summary`
- optionally `patient_question_plus_summary`

### Biomedical Model

Model: `NeuML/biomedbert-base-embeddings`

Reason for selection:
- Biomedical sentence embedding model based on PubMed/BiomedBERT-style representations.
- Produces 768-dimensional embeddings.
- Designed for medical/scientific text similarity, semantic search, and clustering.
- Gives a domain-specific comparison against the general-purpose BGE model.

Use for:
- `patient_question`
- `conversation_summary`
- optionally `patient_question_plus_summary`

## Task 6 Plan

Generate embeddings separately for:

1. `patient_question`
2. `conversation_summary`
3. `patient_question_plus_summary` as an optional combined representation

For each text field, generate embeddings with both selected models. This will allow comparison between a general semantic embedding space and a biomedical-specific embedding space.
