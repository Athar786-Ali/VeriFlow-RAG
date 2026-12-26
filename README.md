---
title: VeriFlow-RAG
emoji: 💬
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: streamlit_app.py
pinned: false
---

# VeriFlow-RAG

### Evidence-grounded customer support powered by Hybrid RAG

VeriFlow-RAG is a professional customer-support assistant that answers questions using an indexed knowledge base instead of relying on unsupported model knowledge.

The system combines dense retrieval, BM25 lexical search, Reciprocal Rank Fusion, Cross-Encoder reranking, conversation memory, semantic caching, source citations, and calibrated answer abstention in one reproducible RAG pipeline.

The project includes a polished Streamlit interface, a leakage-free Ground Truth benchmark, automated evaluation tools, and a deployment-ready Chroma vector store.

---

## Highlights

- Hybrid retrieval using dense embeddings and BM25.
- Reciprocal Rank Fusion for candidate aggregation.
- Cross-Encoder reranking for accurate final ranking.
- Parent-document collapse to reduce duplicate results.
- Evidence-grounded answers with visible source passages.
- Calibrated refusal for unsupported questions.
- Conversation memory for follow-up questions.
- Semantic answer cache with corpus-version validation.
- Leakage-free Corpus, Development, and Test splits.
- Reproducible retrieval and answerability evaluation.
- Professional Streamlit interface.
- Streamlit Cloud-ready configuration.
- No external LLM calls during offline evaluation.

---

## User Interface

The Streamlit application provides:

- A professional responsive chat interface.
- Suggested starter questions.
- Live knowledge-base status.
- Indexed topic and category information.
- Conversation reset controls.
- Optional semantic answer caching.
- Grounded-answer and refusal states.
- Source evidence expanders.
- Retrieval, latency, confidence, and cache diagnostics.
- Safe error handling without exposing secrets or local paths.

Example questions:

- How can I cancel my order?
- What payment methods are accepted?
- How long does a refund take?
- How can I track my order?
- How do I update my shipping address?
- Where can I find my invoice?

---

## System Architecture

```mermaid
flowchart TD
    A[Raw Bitext Dataset] --> B[Leakage-Free Split]
    B --> C[Corpus]
    B --> D[Development Set]
    B --> E[Final Test Set]

    C --> F[Document Distillation]
    F --> G[Section-Aware Chunking]
    G --> H[Dense Embeddings]
    H --> I[(Chroma Vector Store)]

    Q[User Question] --> M[Conversation Memory]
    M --> R[Standalone Query]

    R --> DR[Dense Retrieval]
    R --> BM[BM25 Retrieval]

    DR --> RF[Reciprocal Rank Fusion]
    BM --> RF

    RF --> CE[Cross-Encoder Reranking]
    CE --> DC[Document Collapse]
    DC --> CB[Context Building]

    CB --> CA[Semantic Cache Lookup]
    CA -->|Cache Hit| ANS[Grounded Answer]
    CA -->|Cache Miss| AG[Abstention Gate]

    AG -->|Supported| LLM[Groq LLM Generation]
    AG -->|Unsupported| REF[Safe Refusal]

    LLM --> CV[Citation Validation]
    CV --> ANS
    ANS --> UI[Streamlit Interface]
    REF --> UI
```

---

## Retrieval Pipeline

The retrieval process runs in multiple stages:

1. **Question preprocessing**  
   The user question is normalized for lexical search while preserving a natural version for semantic retrieval.

2. **Conversation-aware rewriting**  
   Follow-up questions are converted into standalone questions using recent conversation context.

3. **Dense retrieval**  
   The query is embedded using:

   ```text
   BAAI/bge-small-en-v1.5
   ```

4. **BM25 retrieval**  
   Lexical matching retrieves documents containing important query terms.

5. **Reciprocal Rank Fusion**  
   Dense and BM25 rankings are merged without directly mixing incompatible score scales.

6. **Cross-Encoder reranking**  
   Candidate query–chunk pairs are reranked using:

   ```text
   cross-encoder/ms-marco-MiniLM-L-6-v2
   ```

7. **Document collapse**  
   Multiple chunks from the same parent document are collapsed into one document-level result.

8. **Context building**  
   Relevant chunks are selected using score, token-budget, document-diversity, and freshness constraints.

9. **Abstention gate**  
   Questions below the calibrated support threshold are refused before generation.

10. **Grounded generation**  
    The language model receives only the selected numbered sources and must cite them in its answer.

---

## Current Knowledge Base

The current leakage-free knowledge base contains:

| Property | Value |
|---|---:|
| Parent documents | 27 |
| Indexed chunks | 432 |
| Categories | 11 |
| Embedding dimensions | 384 |
| Corpus version | `d4e8e694dafb7088` |
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

The application reads these values dynamically from the active index. They are not hard-coded in the interface.

---

## Leakage-Free Ground Truth

The original dataset contains:

| Property | Value |
|---|---:|
| Raw rows | 26,872 |
| Unique intents | 27 |
| Unique normalized question groups | 24,073 |

The split unit is:

```text
(intent, normalized_question)
```

This prevents duplicate versions of the same question from appearing in multiple splits.

### Split design

| Split | Unique query groups | Raw rows | Purpose |
|---|---:|---:|---|
| Corpus | 22,723 | 25,314 | Build the indexed knowledge base |
| Development | 540 | 620 | Calibrate thresholds and configurations |
| Test | 810 | 938 | Final untouched evaluation |

Leakage checks confirmed:

```text
Development rows entering corpus:        0
Test rows entering corpus:               0
Development rows sampled for documents:  0
Test rows sampled for documents:         0
```

The Ground Truth is defined at the **parent-document level**:

```text
question → expected intent → expected document ID
```

Chunk-level and section-level Ground Truth are intentionally not claimed because they would require manual annotation.

---

## Evaluation Results

### Strict Retrieval Evaluation

The official evaluation uses 810 held-out test questions.

| Metric | Result |
|---|---:|
| Hit Rate@1 | **92.59%** |
| Hit Rate@3 | **99.14%** |
| Hit Rate@5 | **100.00%** |
| Mean Reciprocal Rank | **95.92%** |
| Category Accuracy@1 | **99.26%** |
| Document Context Recall | **97.90%** |
| Document Context Precision | **70.68%** |

### Lenient Diagnostic Evaluation

This diagnostic view also accepts another document from the correct category as relevant.

| Metric | Result |
|---|---:|
| Lenient Hit@1 | 99.26% |
| Lenient Hit@3 | 99.88% |
| Lenient Hit@5 | 100.00% |
| Lenient MRR | 99.60% |

The lenient metrics are diagnostic only. Strict document-level metrics remain the official results.

### Answerability Evaluation

The abstention threshold was calibrated using only the Development set:

```text
ABSTAIN_FLOOR = 0.6260
```

The final test used:

- 810 answerable questions.
- 100 out-of-scope questions.

| Metric | Result |
|---|---:|
| Accuracy | 90.22% |
| Precision | 98.00% |
| Recall | 90.86% |
| F1 | 94.30% |
| Balanced Accuracy | 87.93% |
| False Answer Rate | 15.00% |
| False Refusal Rate | 9.14% |

The main remaining challenge is handling questions that are topically relevant but require private data, live account access, unauthorized actions, or capabilities unavailable to the static knowledge base.

---

## Project Structure

```text
VeriFlow-RAG/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── styles.css
│   └── veriflow_logo.svg
│
├── data/
│   └── Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv
│
├── eval/
│   ├── _evalcommon.py
│   ├── generate_splits.py
│   ├── export_ground_truth.py
│   ├── generate_negative_ground_truth.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_answerability.py
│   ├── run_ground_truth_pipeline.py
│   ├── splits.jsonl
│   ├── split_manifest.json
│   ├── corpus_build_manifest.json
│   ├── ground_truth_manifest.json
│   ├── retrieval_ground_truth_dev.jsonl
│   ├── retrieval_ground_truth_test.jsonl
│   ├── out_of_scope_ground_truth_dev.jsonl
│   ├── out_of_scope_ground_truth_test.jsonl
│   ├── negative_ground_truth_manifest.json
│   ├── DEFERRED_IDEAS.md
│   └── results/
│
├── tests/
│   ├── conftest.py
│   ├── test_splits.py
│   ├── test_corpus_build.py
│   ├── test_ground_truth.py
│   ├── test_negatives.py
│   ├── test_pipeline_guards.py
│   └── test_streamlit_ui.py
│
├── chroma_db/
├── documents.json
│
├── 01_documents.py
├── 02_preprocessing.py
├── 03_chunking.py
├── 04_vector_representation.py
├── 05_create_chroma_store.py
├── 06_retrieve_context.py
├── 07_prompting.py
├── 08_memory.py
├── 09_assistant.py
│
├── _bootstrap.py
├── calibrate.py
├── setup.py
├── smoke_test.py
├── streamlit_app.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Main Files

| File | Responsibility |
|---|---|
| `01_documents.py` | Builds distilled parent documents from corpus-only responses |
| `02_preprocessing.py` | Provides natural-text and normalized-text preprocessing |
| `03_chunking.py` | Creates section-aware, sentence-aligned chunks |
| `04_vector_representation.py` | Implements dense, BM25, RRF, and Cross-Encoder retrieval |
| `05_create_chroma_store.py` | Builds the persistent Chroma vector store |
| `06_retrieve_context.py` | Selects and formats grounded context |
| `07_prompting.py` | Handles abstention, LLM generation, and citation validation |
| `08_memory.py` | Provides conversation memory and semantic caching |
| `09_assistant.py` | Orchestrates the complete runtime pipeline |
| `streamlit_app.py` | Professional Streamlit user interface |
| `calibrate.py` | Calibrates the answerability threshold using Development data |
| `eval/` | Ground Truth creation and reproducible evaluation |
| `tests/` | Leakage, retrieval, protocol, and interface validation |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Athar786-Ali/VeriFlow-RAG.git
cd YOUR_REPOSITORY
```

### 2. Create a virtual environment

#### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

#### Linux or macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the API key

Copy the example environment file:

#### Windows

```powershell
Copy-Item .env.example .env
```

#### Linux or macOS

```bash
cp .env.example .env
```

Set your Gemini API key (recommended) or Groq API key inside `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FAST_MODEL=gemini-3.5-flash-lite
ABSTAIN_FLOOR=0.6260
```

Alternatively, you can leave `GEMINI_API_KEY` empty and set `GROQ_API_KEY=your_groq_api_key`.

Never commit `.env`.

---

## Run the Application

```bash
streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

The live application requires a valid Gemini or Groq API key for answer generation.

Retrieval, Ground Truth evaluation, threshold calibration, and offline smoke testing do not require an external LLM call.

---

## Run Offline Validation

```bash
python smoke_test.py --offline
```

Expected result:

```text
9/9 checks passed
```

Run the complete test suite:

```bash
python -m pytest -q
```

Current test status:

```text
73 tests passed
```

---

## Rebuild the Knowledge Base

The repository includes the current Chroma store for deployment.

A rebuild is only required when the raw dataset, document-building logic, chunking logic, embedding model, or split definition changes.

Ensure the source CSV exists under `data/`, then run:

```bash
python eval/generate_splits.py
python 05_create_chroma_store.py --reset
python eval/export_ground_truth.py
python eval/generate_negative_ground_truth.py --force
python calibrate.py
```

The build fails safely if:

- the split file is missing;
- the dataset hash does not match;
- Development or Test rows enter the corpus;
- a sampled document row is not assigned to the Corpus split;
- the Ground Truth does not map to the rebuilt documents.

---

## Run the Complete Evaluation Pipeline

```bash
python eval/run_ground_truth_pipeline.py --all
```

The orchestrator performs the workflow in the required order:

1. Validate or generate the splits.
2. Build or validate the corpus.
3. Export the Ground Truth.
4. Generate the negative Ground Truth.
5. Run tests.
6. Calibrate using Development data.
7. Evaluate Development retrieval.
8. Evaluate final Test retrieval.
9. Evaluate final Test answerability.
10. Generate the final reports.

Important outputs are saved under:

```text
eval/results/
```

Including:

```text
abstention_dev_summary.json
retrieval_test_full_summary.json
retrieval_test_full_errors.csv
retrieval_test_full_per_query.jsonl
answerability_test_summary.json
answerability_test_errors.csv
answerability_test_per_query.jsonl
final_ground_truth_report.md
final_ground_truth_report.json
```

---

## Streamlit Cloud Deployment

### Required repository files

The deployed repository must contain:

- `streamlit_app.py`
- `_bootstrap.py`
- `requirements.txt`
- `.streamlit/config.toml`
- `assets/`
- `documents.json`
- the complete active `chroma_db/`
- all runtime modules from `01_documents.py` through `09_assistant.py`

The raw dataset is not required for normal application startup when the current vector store is included.

### Deployment steps

1. Push the repository to GitHub.
2. Open Streamlit Community Cloud.
3. Select the GitHub repository.
4. Set the main file path to:

   ```text
   streamlit_app.py
   ```

5. Add the following secrets in Streamlit Cloud (or Hugging Face Spaces → Settings → Variables and secrets):

   ```toml
   GEMINI_API_KEY = "your_gemini_api_key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   GEMINI_FAST_MODEL = "gemini-3.5-flash-lite"
   ABSTAIN_FLOOR = "0.6260"
   ```

   *(Alternatively, set `GROQ_API_KEY` instead of `GEMINI_API_KEY`.)*

6. Deploy the application.

Do not upload `.env` or include API keys in GitHub.

---

## Semantic Cache

VeriFlow-RAG stores reusable answers in a local semantic cache.

A cached answer is returned only when:

- the new question is sufficiently similar;
- the relevant top document is compatible;
- the cache entry belongs to the active corpus version;
- the cache entry has not expired.

Changing the knowledge base changes the corpus fingerprint, which automatically invalidates older cache entries.

The cache is local and regenerable:

```text
cache_db/
```

It should not be committed to Git.

---

## Grounding and Citation Rules

The generation layer is instructed to:

- answer only from the numbered context sources;
- avoid unsupported claims;
- cite the source IDs it uses;
- return an unanswerable result when evidence is insufficient;
- avoid inventing controls, policies, requirements, or procedures.

Citation validation confirms that returned source IDs exist in the supplied context.

This is not equivalent to full claim-level entailment verification. Human review or a dedicated faithfulness evaluator is still required for certified answer-quality evaluation.

---

## Known Limitations

- Out-of-scope questions are auto-curated and not yet human-reviewed.
- Chunk-level Ground Truth is not implemented.
- Section-level Ground Truth is not implemented.
- Final answer correctness has not been human-certified.
- Faithfulness and citation correctness are not yet evaluated claim by claim.
- A retrieval threshold cannot independently enforce authorization, privacy, or live-data capability policies.
- Similar intents may retrieve a correct-category sibling document before the strict expected document.
- Reference answers should not be evaluated primarily with Exact Match, BLEU, or ROUGE.

---

## Recommended Next Improvements

1. Human-review the unsafe and unsupported-capability negative questions.
2. Add a capability and policy gate for unauthorized or live-data requests.
3. Evaluate generation correctness and faithfulness on a reviewed sample.
4. Add manually annotated chunk-level relevance for a focused subset.
5. Test the stale-document guard using a controlled outdated-document fixture.
6. Compare retrieval configurations using paired statistical significance tests.

---

## Reproducibility

Every evaluation artifact records or validates:

- source dataset hash;
- split manifest hash;
- corpus version;
- retrieval configuration;
- embedding and reranking models;
- evaluation timestamp;
- per-query outputs;
- aggregate metrics;
- threshold-selection results.

The final Test set is evaluated only after the Development threshold has been selected and frozen.

Semantic cache and external LLM generation are disabled during retrieval and answerability evaluation.

---

## Technology Stack

- Python
- Streamlit
- ChromaDB
- Sentence Transformers
- BGE embeddings
- BM25
- Reciprocal Rank Fusion
- Cross-Encoder reranking
- Groq API
- Pandas
- NumPy
- scikit-learn
- Pytest

---

## Project Status

```text
Ground Truth V1:          Complete
Leakage-free corpus:      Complete
Document retrieval:       Evaluated
Answerability gate:       Evaluated
Professional UI:          Complete
Streamlit Cloud support:  Ready
Chunk-level annotation:   Not implemented
Human answer evaluation:  Not implemented
```

---

## Disclaimer

VeriFlow-RAG is a research and demonstration project.

It provides answers from an indexed static knowledge base and does not have access to real customer accounts, private transactions, order systems, payment systems, or live delivery information.

It should not be treated as an authorized operational customer-service agent without additional security, privacy, policy, and system-integration controls.