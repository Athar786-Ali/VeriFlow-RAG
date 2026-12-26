---
title: VeriFlow-RAG
emoji: 💬
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: streamlit_app.py
pinned: false
---

<div align="center">

# VeriFlow-RAG

### Evidence-grounded customer support powered by Hybrid RAG

[![Live Demo](https://img.shields.io/badge/Live%20Demo-veriflow--rag.streamlit.app-2F6FED?style=for-the-badge&logo=streamlit&logoColor=white)](https://veriflow-rag.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Gemini](https://img.shields.io/badge/LLM-Gemini%203.5%20Flash%20Lite%20%7C%20Groq-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-FF6F00?style=for-the-badge)](https://www.trychroma.com/)

![Hit@1](https://img.shields.io/badge/Hit%401-92.59%25-16A34A?style=flat-square)
![Hit@5](https://img.shields.io/badge/Hit%405-100.00%25-16A34A?style=flat-square)
![MRR](https://img.shields.io/badge/MRR-95.92%25-2563EB?style=flat-square)
![Answerability F1](https://img.shields.io/badge/Answerability%20F1-94.30%25-7C3AED?style=flat-square)
![Leakage](https://img.shields.io/badge/Data%20Leakage-0%20Rows-0F766E?style=flat-square)

**[Try the Live App](https://veriflow-rag.streamlit.app/)** · **[Architecture](#system-architecture)** · **[Evaluation Results](#evaluation-results)** · **[Quick Start](#installation)** · **[Deployment](#deployment)**

</div>

---

VeriFlow-RAG is an evidence-grounded customer-support assistant that answers strictly from an indexed knowledge base instead of relying on unsupported model memory.

It combines **dense vector search**, **BM25 lexical search**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking**, **conversation memory**, **intent-aware semantic caching**, **source citation validation**, and a **calibrated pre-generation abstention gate** — packaged with a leakage-free Ground Truth benchmark and a deployed Streamlit interface.

---

## Live Demo

- **Production App:** [https://veriflow-rag.streamlit.app/](https://veriflow-rag.streamlit.app/)
- **Source Repository:** [https://github.com/Athar786-Ali/VeriFlow-RAG](https://github.com/Athar786-Ali/VeriFlow-RAG)

> Note: On Streamlit Cloud's free tier, the app may sleep after inactivity and take a few seconds to wake up. The first question after a cold start also loads the local embedding and reranker models; follow-up and cached questions respond much faster.

### Example Prompts to Try

- *How do I cancel an order I just placed?*
- *What payment methods can I use?*
- *How long does delivery usually take?*
- *How do I get a refund for a returned item?*
- *And what about a refund for it?* (multi-turn follow-up rewriting)
- *What is the capital of Australia?* (triggers safe pre-generation refusal)

---

## Highlights

- **Hybrid Retrieval:** Dense embeddings (`BAAI/bge-small-en-v1.5`) + BM25 lexical search merged with Reciprocal Rank Fusion.
- **Cross-Encoder Reranking:** Reranks candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` and collapses chunks to parent documents.
- **Pre-Generation Abstention Gate:** Refuses out-of-scope questions *before* calling the LLM using a dev-calibrated threshold (`ABSTAIN_FLOOR=0.6260`).
- **Dual LLM Provider Support:** Works seamlessly with **Google Gemini (`gemini-3.5-flash-lite`)** (default/recommended) or **Groq (`llama-3.3-70b-versatile`)** via OpenAI-compatible JSON mode, with live config resolution from `.env` or `st.secrets`.
- **Grounded Citation Checks:** Structured JSON responses whose cited `source_ids` are verified against the exact retrieved context.
- **Two-Layer Memory:** Conversation rewriting for follow-ups + corpus-versioned semantic answer cache with TTL and one-click invalidation.
- **Leakage-Free Benchmark:** Strict `(intent, normalized_question)` splits with zero dev/test leakage into the indexed corpus.
- **Safe Error Handling:** Clean user-facing messages with no tracebacks, local paths, or leaked credentials.
- **Offline Evaluation:** Retrieval, calibration, and offline smoke tests run with zero external LLM calls and no semantic cache.

---

## User Interface

- Responsive chat interface with branded theme and inline SVG logo.
- Suggested starter questions for instant testing.
- Live sidebar metrics read directly from the active Chroma index (document count, chunk count, corpus version, categories, topics covered).
- Answer-cache controls (live/stale counts, purge stale entries, toggle cache on/off, per-answer invalidation via *Report an incorrect answer*).
- Expandable **Sources** viewer and diagnostic pills (`retrieval score`, `confidence`, `cached similarity`, `below answer threshold`, `outdated source(s) blocked`, `invalid citations`, `latency ms`).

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

    AG -->|Supported| LLM["Gemini / Groq LLM (JSON Mode)"]
    AG -->|Unsupported| REF[Safe Refusal]

    LLM --> CV[Citation Validation]
    CV --> ANS
    ANS --> UI[Streamlit Interface]
    REF --> UI
```

---

## Retrieval Pipeline

1. **Preprocessing:** Produces a normalized query for lexical search alongside a natural query for semantic search.
2. **Conversation-aware rewriting:** Short or deictic follow-ups (e.g., *"And what about a refund for it?"*) are rewritten into standalone questions before retrieval and cache lookup.
3. **Dense retrieval:** Encodes queries with `BAAI/bge-small-en-v1.5` against the committed Chroma store.
4. **BM25 retrieval:** Captures exact lexical matches for domain terms and phrases.
5. **Reciprocal Rank Fusion:** Combines dense and BM25 rankings without mixing incompatible raw score scales.
6. **Cross-Encoder reranking:** Rescores candidate query–chunk pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
7. **Parent-document collapse:** Deduplicates multiple chunks from the same parent document.
8. **Context building:** Selects evidence within score, token-budget, diversity, and freshness constraints.
9. **Abstention gate:** Refuses questions scoring below `ABSTAIN_FLOOR` before constructing any LLM request.
10. **Grounded generation & citation validation:** Prompts the LLM with numbered sources only, enforces JSON output, and checks returned `source_ids` against supplied sources.

---

## Current Knowledge Base

| Property | Value |
|---|---:|
| Parent documents | 27 |
| Indexed chunks | 432 |
| Categories | 11 |
| Embedding dimensions | 384 |
| Corpus version | `d4e8e694dafb7088` |
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

All counts and the corpus fingerprint are read dynamically from the live index at startup.

---

## Leakage-Free Ground Truth

The source Bitext dataset contains **26,872** raw rows across **27** unique intents and **24,073** unique normalized question groups. Splitting on `(intent, normalized_question)` ensures duplicate phrasings never cross split boundaries.

| Split | Unique query groups | Raw rows | Purpose |
|---|---:|---:|---|
| Corpus | 22,723 | 25,314 | Build the indexed knowledge base |
| Development | 540 | 620 | Calibrate thresholds and configurations |
| Test | 810 | 938 | Final untouched evaluation |

Leakage audit:

```text
Development rows entering corpus:        0
Test rows entering corpus:               0
Development rows sampled for documents:  0
Test rows sampled for documents:         0
```

Ground Truth is defined at the **parent-document level**: `question → expected intent → expected document ID`. Chunk- and section-level Ground Truth are intentionally not claimed without manual annotation.

---

## Evaluation Results

### Strict Retrieval (810 held-out test queries)

| Metric | Result |
|---|---:|
| Hit Rate@1 | **92.59%** |
| Hit Rate@3 | **99.14%** |
| Hit Rate@5 | **100.00%** |
| Mean Reciprocal Rank (MRR) | **95.92%** |
| Category Accuracy@1 | **99.26%** |
| Document Context Recall | **97.90%** |
| Document Context Precision | **70.68%** |

### Lenient Diagnostic View

Accepts another document in the same category as relevant (diagnostic only; strict document-level metrics above remain official).

| Metric | Result |
|---|---:|
| Lenient Hit@1 | 99.26% |
| Lenient Hit@3 | 99.88% |
| Lenient Hit@5 | 100.00% |
| Lenient MRR | 99.60% |

### Answerability Gate (810 answerable + 100 out-of-scope test queries)

Calibrated exclusively on the Development split: `ABSTAIN_FLOOR = 0.6260`.

| Metric | Result |
|---|---:|
| Accuracy | **90.22%** |
| Precision | **98.00%** |
| Recall | **90.86%** |
| F1 | **94.30%** |
| Balanced Accuracy | **87.93%** |
| False Answer Rate | 15.00% |
| False Refusal Rate | 9.14% |

---

## Project Structure

```text
VeriFlow-RAG/
├── .streamlit/config.toml         # Theme, headless server, and safe error config
├── assets/                        # Custom CSS and inline SVG logo
├── chroma_db/                     # Committed persistent vector store (27 docs, 432 chunks)
├── documents.json                 # Distilled parent documents
├── eval/                          # Splits, Ground Truth manifests, evaluators, and results/
├── tests/                         # Split, corpus, guard, negative, and Streamlit UI tests
├── 01_documents.py                # Corpus-only parent document distillation
├── 02_preprocessing.py            # Natural + normalized text preprocessing
├── 03_chunking.py                 # Section-aware, sentence-aligned chunking
├── 04_vector_representation.py    # Dense, BM25, RRF, and Cross-Encoder retrieval
├── 05_create_chroma_store.py      # Chroma vector store builder
├── 06_retrieve_context.py         # Context selection and formatting
├── 07_prompting.py                # Provider auto-detection, abstention gate, JSON generation
├── 08_memory.py                   # Conversation rewriter and semantic cache
├── 09_assistant.py                # End-to-end runtime orchestrator
├── _bootstrap.py                  # pysqlite3 shim for Linux / Streamlit Cloud
├── calibrate.py                   # Development-split threshold calibration
├── setup.py                       # One-shot local setup and validation
├── smoke_test.py                  # Full and --offline end-to-end checks
├── streamlit_app.py               # Streamlit web interface
├── .env.example                   # Environment template (no secrets)
├── requirements.txt               # CPU-only PyTorch + app dependencies
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Athar786-Ali/VeriFlow-RAG.git
cd VeriFlow-RAG
```

### 2. Create and activate a virtual environment

```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure your API key

```bash
cp .env.example .env        # Windows: Copy-Item .env.example .env
```

Add **either** a Google Gemini key (recommended) or a Groq key in `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FAST_MODEL=gemini-3.5-flash-lite
ABSTAIN_FLOOR=0.6260
```

Alternatively, leave `GEMINI_API_KEY` blank and set `GROQ_API_KEY=your_groq_api_key`. Never commit `.env`.

### 5. Run the application

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

---

## Verification & Testing

```bash
# Offline smoke test (no external API calls)
python smoke_test.py --offline

# Full smoke test (calls configured LLM + verifies cache hit & refusal)
python smoke_test.py

# Test suite
python -m pytest -q
```

- Without the optional raw Bitext CSV in `data/`, **67** runtime, guard, and UI tests pass (the 6 split/corpus-build tests require `data/*.csv`).
- With the raw dataset present, all **73** tests pass.

---

## Deployment

This repository is pre-configured for both **Streamlit Community Cloud** and **Hugging Face Spaces (Streamlit SDK, 16 GB RAM Free)**.

### Streamlit Community Cloud

1. Push the repository to GitHub (never commit `.env` or `cache_db/`).
2. Open [share.streamlit.io](https://share.streamlit.io/) and select `Athar786-Ali/VeriFlow-RAG`.
3. Set main file path to `streamlit_app.py`.
4. Add secrets in **Settings → Secrets** (top-level TOML, no section header):

   ```toml
   GEMINI_API_KEY = "your_gemini_api_key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   GEMINI_FAST_MODEL = "gemini-3.5-flash-lite"
   ABSTAIN_FLOOR = "0.6260"
   ```

   *(Or set `GROQ_API_KEY` instead of `GEMINI_API_KEY`.)*
5. Click **Deploy** (and **Reboot app** after changing secrets for the first time).

### Hugging Face Spaces (Alternative — 16 GB Free RAM)

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) using SDK **Streamlit** and **CPU basic (Free)**.
2. Push this repository (the YAML header at the top of this `README.md` configures the Space automatically).
3. Add the same `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_FAST_MODEL`, and `ABSTAIN_FLOOR` keys under **Settings → Variables and secrets**.

---

## Rebuild Knowledge Base & Evaluation

The active `chroma_db/` is already committed for immediate deployment. To rebuild from scratch, place the raw Bitext CSV under `data/` and run:

```bash
python eval/generate_splits.py
python 05_create_chroma_store.py --reset
python eval/export_ground_truth.py
python eval/generate_negative_ground_truth.py --force
python calibrate.py
```

To reproduce the complete benchmark pipeline (splits → corpus validation → Ground Truth → tests → calibration → dev/test retrieval → answerability → reports):

```bash
python eval/run_ground_truth_pipeline.py --all
```

Generated artifacts are saved under `eval/results/`, including `abstention_dev_summary.json`, `retrieval_test_full_summary.json`, `answerability_test_summary.json`, `final_ground_truth_report.md`, and per-query error logs. Every artifact records dataset hashes, split manifest hashes, corpus version, model names, and disables both semantic caching and external LLM calls.

---

## Semantic Cache

Reusable answers are stored in a local disposable Chroma collection (`cache_db/`, gitignored). A cached entry is served only when:

1. Query similarity clears the primary bar (`CACHE_THRESHOLD=0.93`), **or** clears the secondary bar (`CACHE_THRESHOLD_SECONDARY=0.88`) while resolving to the same top retrieved document.
2. Its `corpus_version` matches the active knowledge base.
3. It has not exceeded `CACHE_TTL_DAYS=30`.

Rebuilding the corpus changes its fingerprint and automatically invalidates older entries.

---

## Grounding, Limitations & Next Steps

Citation validation verifies that returned `source_ids` exist in the supplied context — it does **not** prove claim-level entailment.

**Known limitations:**
- Out-of-scope questions are auto-curated and not yet human-reviewed.
- Chunk-level and section-level Ground Truth are not implemented.
- Final answer correctness has not been human-certified or evaluated claim by claim.
- A retrieval threshold alone cannot enforce authorization, privacy, or live-data capability policies.
- Closely related intents can occasionally surface a same-category sibling document ahead of the strict target document.

**Planned improvements:**
1. Human-review unsafe and unsupported-capability negative questions.
2. Add a policy/capability gate for private, unauthorized, or live-account requests.
3. Evaluate generation faithfulness claim by claim on a reviewed sample.
4. Add manual chunk-level relevance annotations for a focused subset.
5. Add controlled stale-document fixtures and paired significance tests across retrieval configs.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Interface | Streamlit, custom CSS, inline SVG |
| Retrieval | Sentence Transformers (`BAAI/bge-small-en-v1.5`), BM25 (`rank-bm25`), Reciprocal Rank Fusion |
| Reranking | Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| Vector Store & Cache | ChromaDB (`pysqlite3-binary` on Linux) |
| LLM Generation | Google Gemini API (`gemini-3.5-flash-lite`) or Groq API (`llama-3.3-70b-versatile`) via `openai` SDK |
| Data & Evaluation | Pandas, NumPy, Pytest |

---

## Project Status

| Area | Status |
|---|---|
| Live Deployment | **Live** — [veriflow-rag.streamlit.app](https://veriflow-rag.streamlit.app/) |
| Gemini API Integration | **Complete** (`gemini-3.5-flash-lite`, Groq fallback kept) |
| Hugging Face Spaces Config | **Ready** (YAML frontmatter included) |
| Leakage-Free Corpus & Ground Truth V1 | **Complete** |
| Retrieval & Answerability Benchmark | **Evaluated** (92.59% Hit@1 · 100% Hit@5 · 94.30% F1) |
| Chunk-Level & Human Faithfulness Eval | Not implemented |

---

## Disclaimer

VeriFlow-RAG is a research and demonstration project. It answers solely from a static indexed knowledge base and has no access to real customer accounts, private transactions, order systems, payment systems, or live delivery status. Do not deploy it as an operational customer-support agent without additional authentication, authorization, privacy, policy, and system-integration controls.
