<div align="center">

# DocuQuery

### Document Q&A Chatbot with Verified Citations, OCR, Hybrid Search & Benchmarks

Upload text-based **or scanned** PDFs, ask multi-turn questions in plain English, and get grounded answers backed by **verified passage numbers**, **file names**, **page numbers**, and **measured evaluation results** — hosted locally on your machine.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%201.69-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemini API](https://img.shields.io/badge/LLM%20%26%20OCR-Google%20Gemini-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Tests](https://img.shields.io/badge/pytest-14%20passed-2EA44F?style=flat-square&logo=pytest&logoColor=white)](tests/test_docuquery.py)
[![License](https://img.shields.io/github/license/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations?style=flat-square)](LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations?style=flat-square)](https://github.com/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations/commits/main)

**[Features](#-key-features)** · **[Workflow](#-workflow)** · **[Evaluation Results](#-evaluation-results)** · **[Quick Start](#-quick-start)** · **[Testing](#-testing)** · **[Limitations](#-limitations)** · **[Roadmap](#-roadmap)**

</div>

---

<!-- Optional: add screenshots or a short recording in docs/demo.gif and uncomment below -->
<!-- ![DocuQuery demo](docs/demo.gif) -->

## Key Features

| Feature | How it works |
| --- | --- |
| **Multi-PDF Upload & Limits** | Upload multiple PDFs at once with upfront checks (`25 MB` max size, `100` pages max per PDF) and a live `st.progress` bar. |
| **Smart Gemini Vision OCR** | Triggers OCR on blank pages **and** low-word scanned pages (`< 20` selectable words), with 3x retry backoff and per-page fault isolation so one bad page never aborts the run. |
| **OCR-Aware Persistent Cache** | Stores chunks (`JSON`), vectors (compressed `NPZ`), and OCR metadata in `index_cache/`, keyed by SHA-256 of file names, bytes, chunk settings, **and** `use_ocr` / `min_words`. |
| **Saved Indexes Sidebar** | Browse, **Load**, or **Delete** previously indexed PDFs with `OCR on` / `OCR off` labels and failed-page warning banners. |
| **Hybrid Search (BM25 + Embeddings)** | Combines `all-MiniLM-L6-v2` cosine similarity with pure-Python Okapi BM25 using Reciprocal Rank Fusion (RRF), plus a conservative `min_score = 0.20` noise floor. |
| **LLM Follow-up Rewriting** | Rewrites real follow-ups (e.g., *"What if it is stolen?"*) into standalone search queries while leaving short new-topic questions untouched (zero extra call on turn 1). |
| **Verified Citations** | Numbers retrieved chunks `[1]..[k]`, requests structured JSON (`answer` + `cited_sources`), validates every cited number in Python, forces `[]` on refusals, and labels the expander **`Passages searched (X of Y cited)`** with similarity scores. |
| **Local-Only Hosting** | Bound strictly to `localhost:9555` with telemetry disabled and zero external vector database required. |

---

## Workflow

How DocuQuery works from **PDF upload** to **verified cited answer**:

```mermaid
flowchart TB
    classDef user fill:#DBEAFE,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    classDef check fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef ai fill:#EDE9FE,stroke:#7C3AED,stroke-width:2px,color:#4C1D95
    classDef store fill:#DCFCE7,stroke:#16A34A,stroke-width:2px,color:#14532D
    classDef good fill:#CCFBF1,stroke:#0D9488,stroke-width:2px,color:#134E4A
    classDef safe fill:#FEE2E2,stroke:#DC2626,stroke-width:2px,color:#7F1D1D
    classDef step fill:#F1F5F9,stroke:#475569,stroke-width:1.8px,color:#0F172A

    subgraph S1["1. Prepare Your PDFs (Runs Once)"]
        A(["Upload PDF(s) or Load from Sidebar"]):::user
        B{"Cached (with same OCR mode)?"}:::check
        C["Extract Text or Gemini OCR (< 20 words, retries)"]:::ai
        D["Split into 100-Word Chunks (20 Overlap)"]:::step
        E["Create Embeddings (all-MiniLM-L6-v2)"]:::ai
        F[("Save to index_cache/ (JSON + NPZ)")]:::store
    end

    subgraph S2["2. Understand & Hybrid Search"]
        G(["Ask a Question"]):::user
        H["Rewrite Follow-up Only (LLM)"]:::ai
        I["Hybrid BM25 + Embedding Search (RRF, top 4)"]:::step
    end

    subgraph S3["3. Grounded Answer & Verification"]
        J["Gemini Structured Output (answer + cited_sources)"]:::ai
        K{"In the PDF?"}:::check
        L(["Answer + Verified Sources + 'Passages searched'"]):::good
        M(["Refusal: 'I don't know based on these documents.' (0 cited)"]):::safe
    end

    A --> B
    B -- "No (first time)" --> C --> D --> E --> F
    B -- "Yes (instant)" --> I
    F --> I

    G --> H --> I --> J --> K
    K -- "Yes" --> L
    K -- "No" --> M
```

### Runtime Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI
    participant Ingest as Ingest & OCR
    participant Cache as Cache
    participant Search as Hybrid Search
    participant Gemini as Gemini API

    rect rgba(16, 185, 129, 0.14)
        Note over User,Gemini: Step 1 — Load or Index PDFs
        User->>UI: Upload PDF(s) or click Load
        UI->>Ingest: Check SHA-256 ID (incl. use_ocr)
        Ingest->>Cache: Saved?
        alt Cache hit (instant)
            Cache-->>Ingest: Chunks + vectors + metadata
        else Cache miss
            Ingest->>Ingest: Validate limits & read text
            opt Fewer than 20 words + OCR on
                Ingest->>Gemini: Vision OCR (with retries)
                Gemini-->>Ingest: Transcribed text
            end
            Ingest->>Ingest: Chunk (100w/20w) & embed
            Ingest->>Cache: Save JSON + NPZ
        end
        Ingest-->>UI: Ready to chat
    end

    rect rgba(59, 130, 246, 0.14)
        Note over User,Gemini: Step 2 — Ask Questions & Verify Citations
        User->>UI: Ask question / follow-up
        opt Has chat history
            UI->>Gemini: Rewrite follow-up if needed
            Gemini-->>UI: Standalone search query
        end
        UI->>Search: BM25 + Cosine RRF (top 4)
        Search-->>UI: Numbered passages [1]..[4]
        UI->>Gemini: Context + history + JSON schema
        Gemini-->>UI: Answer + cited_sources
        UI->>UI: Validate IDs (empty on refusal)
        UI-->>User: Answer + "Passages searched (X of Y cited)"
    end
```

---

## Evaluation Results

All numbers below come from real local runs using `evaluate.py` (`gemini-2.5-flash` and `all-MiniLM-L6-v2`).

### 1. Live End-to-End Evaluation — `samples/campus_handbook.pdf` (6 pages, 22 questions)

| Metric | Baseline *(size=150, overlap=30, dense)* | Current *(size=100, overlap=20, hybrid, min_score=0.20)* | Notes |
| --- | ---: | ---: | --- |
| **Retrieval Hit Rate** | 16 / 16 (100.0%) | **16 / 16 (100.0%)** | Expected page appeared in top `k = 4` (`12` chunks vs `6` baseline). |
| **Answer Accuracy** *(facts + verified citation)* | 15 / 16 (93.8%) | **16 / 16 (100.0%)** | Baseline Q10 cited chunk `[3]` (`page 2`) instead of `page 3`; current run passed **22/22**. |
| **Refusal Accuracy** *(refusal + 0 citations)* | 6 / 6 (100.0%) | **6 / 6 (100.0%)** | Correctly answered `"I don't know based on these documents."` with `cited_sources = []`. |

Full JSON reports: [`tests/eval_current.json`](tests/eval_current.json) (current defaults) and [`tests/eval_baseline.json`](tests/eval_baseline.json) (initial baseline).

### 2. Retrieval Grid Benchmark — 64-Page MIT Mind & Hand Book (`tests/mit_questions.csv`, 16 answerable)

> **Sample PDF:** Download MIT's public [MIT-Mind-and-Handbook-2026-2027.pdf](https://bpb-us-e1.wpmucdn.com/sites.mit.edu/dist/6/1368/files/2026/09/MIT-Mind-and-Handbook-2026-2027.pdf) into `samples/` to reproduce this benchmark locally (it is excluded from git via `.gitignore`).

| Chunk Size | Overlap | `k` | Chunks | Dense Only | Hybrid (BM25 + RRF) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 20 | 3 | 284 | 15/16 (93.8%) | **16/16 (100.0%)** |
| **100** | **20** | **4** | **284** | **16/16 (100.0%)** | **16/16 (100.0%)** *(new default)* |
| 100 | 20 | 6 | 284 | 16/16 (100.0%) | **16/16 (100.0%)** |
| 150 | 30 | 3 | 191 | 12/16 (75.0%) | 14/16 (87.5%) |
| 150 | 30 | 4 | 191 | 14/16 (87.5%) | 15/16 (93.8%) |
| 150 | 30 | 6 | 191 | 15/16 (93.8%) | **16/16 (100.0%)** |
| 200 | 40 | 3 | 151 | 13/16 (81.2%) | **16/16 (100.0%)** |
| 200 | 40 | 4 | 151 | 13/16 (81.2%) | **16/16 (100.0%)** |
| 200 | 40 | 6 | 151 | 15/16 (93.8%) | **16/16 (100.0%)** |

*(At `size=150`, dense-only missed exact directory names `"Safe Ride"` and `"Ombuds Office"` on page 64; smaller 100-word chunks + BM25 RRF fixed both. Saved report: [`tests/eval_mit_hybrid.json`](tests/eval_mit_hybrid.json).)*

### 3. Follow-up Rewriting A/B Test (64-page MIT Handbook)

| Strategy | Hit Rate | Notable Difference |
| --- | ---: | --- |
| Old 8-word concatenation rule | 3 / 4 (75.0%) | Polluted *"What is Intimidation Hazing?"* with the prior stalking question → missed page 44. |
| **LLM follow-up rewriter** *(new default)* | **4 / 4 (100.0%)** | Kept topic switches clean (`[44, 44, 46, 45]`) and improved ranking on every test case. |

---

## Project Structure

```text
DocuQuery-Document-Q-A-Chatbot-with-Page-Citations/
├── .streamlit/
│   └── config.toml            # Local-only Streamlit config (localhost:9555)
├── samples/
│   └── campus_handbook.pdf    # 6-page public synthetic handbook for evaluation
├── src/
│   ├── ingest.py              # Limits, OCR threshold/retries, chunking, embeddings & cache
│   └── answer.py              # BM25+RRF hybrid search, LLM rewriter & verified citations
├── tests/
│   ├── test_docuquery.py      # 14 offline pytest unit tests
│   ├── questions.csv          # 22 evaluation questions for campus_handbook.pdf
│   ├── mit_questions.csv      # 22 evaluation questions for a 64-page handbook benchmark
│   ├── eval_baseline.json     # Saved initial live evaluation report
│   ├── eval_current.json      # Saved live evaluation report with current defaults
│   └── eval_mit_hybrid.json   # Saved hybrid retrieval report
├── app.py                     # Streamlit UI, progress bar, Saved indexes sidebar & chat
├── evaluate.py                # CLI benchmark runner (retrieval, answer, refusal accuracy)
├── .env.example               # Environment variable template
├── .gitignore                 # Ignores .env, venv/, private PDFs, index_cache/ & caches
├── LICENSE
├── README.md
├── requirements.txt           # Pinned runtime dependencies
└── requirements-dev.txt       # Runtime dependencies + pinned pytest
```

---

## Quick Start

### 1. Prerequisites

- **Python 3.10+** (tested on **Python 3.14**)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 2. Install Dependencies

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

</details>

<details>
<summary><b>macOS / Linux</b></summary>

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

</details>

### 3. Configure `.env`

```env
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-2.5-flash
```

### 4. Run Locally

```bash
streamlit run app.py
```

Open **`http://localhost:9555`** in your browser. Press `Ctrl+C` to stop.

---

## Testing

### Unit Tests (offline, no API key needed)

```powershell
pip install -r requirements-dev.txt
pytest -v
```

Latest run: **`14 passed in 10.25s`** (chunking, caching, OCR cache-key bug fix, OCR limits/retries/fault isolation, citation filtering, follow-up rewriting fallback, and BM25 hybrid search).

### Evaluation Benchmark

```powershell
# Fast offline retrieval benchmark (zero API calls)
python evaluate.py --retrieval-only

# Full live evaluation (respects free-tier rate limits with --delay)
python evaluate.py --pdf samples/campus_handbook.pdf --questions tests/questions.csv --delay 4.5

# Compare dense-only vs hybrid BM25 + RRF
python evaluate.py --retrieval-only --dense-only

# Reproduce the 64-page MIT benchmark (after saving the linked PDF to samples/)
python evaluate.py --pdf samples/MIT-Mind-and-Handbook-2026-2027.pdf --questions tests/mit_questions.csv --retrieval-only
```

---

## Configuration

<details>
<summary><b>Default settings & constants</b></summary>

| Parameter | Default | Location | Purpose |
| --- | --- | --- | --- |
| `address` / `port` | `"localhost"` / `9555` | `.streamlit/config.toml` | Local-only access |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | `src/ingest.py` | Local embedding model |
| `DEFAULT_CHUNK_SIZE` | `100` words | `src/ingest.py` | Tuned chunk size |
| `DEFAULT_CHUNK_OVERLAP` | `20` words | `src/ingest.py` | Overlap between chunks |
| `MIN_WORDS_FOR_TEXT_PAGE` | `20` words | `src/ingest.py` | OCR trigger threshold |
| `MAX_FILE_SIZE_MB` | `25` MB | `src/ingest.py` | Max size per uploaded PDF |
| `MAX_PAGES_PER_FILE` | `100` pages | `src/ingest.py` | Max pages per uploaded PDF |
| `OCR_RETRIES` | `3` | `src/ingest.py` | Retries per failing OCR page |
| `DEFAULT_TOP_K` | `4` chunks | `src/answer.py` | Passages passed to Gemini |
| `DEFAULT_MIN_SCORE` | `0.20` | `src/answer.py` | Conservative cosine floor |
| `max_messages` | `6` (3 turns) | `src/answer.py` | Recent chat window |

</details>

---

## Limitations

- **Tables, charts & images:** Plain `pypdf` text extraction reads complex multi-column layouts, tables, and embedded charts poorly.
- **Imperfect answers & citations:** Even with verified passage numbering (and `16/16` on the latest `campus_handbook.pdf` run), the model can still pick the wrong chunk ID on occasion (as seen on Q10 in the earlier `eval_baseline.json` run). Always double-check the expanded **`Passages searched`** text.
- **External API privacy:** While the web app runs strictly on `localhost:9555`, questions, top retrieved passages, and low-word/scanned pages (when OCR is enabled) are sent to Google's Gemini API. Use **non-private documents only**.
- **Score overlap:** Cosine similarity scores for answerable (`0.344–0.815`) and unanswerable (`0.249–0.491`) questions overlap, so a hard score cutoff alone cannot guarantee refusal.
- **API rate limits:** Free-tier Gemini limits (e.g., 15 requests/minute) slow down batch evaluations and large scanned PDFs.
- **File caps:** Uploads are limited to `25 MB` and `100` pages per PDF by default.

---

## Roadmap

- [x] PDF text extraction, overlapping chunking & embeddings
- [x] OCR-aware persistent cache (`index_cache/` JSON + compressed NPZ) & sidebar loader
- [x] Gemini Vision OCR for blank & low-word pages (retries, fault isolation, progress bar, limits)
- [x] Verified chunk citations & honest `"Passages searched"` UI
- [x] LLM follow-up rewriting (validated A/B vs. 8-word rule)
- [x] Hybrid BM25 + embedding search (RRF) tuned on a 64-page real handbook
- [x] `evaluate.py` + public sample PDF + 22-question eval sets + 14 offline `pytest` tests
- [x] Pinned dependencies (`requirements.txt` & `requirements-dev.txt`)
- [ ] Optional: record and add UI screenshots or `docs/demo.gif`

---

## License

Released under the terms in [LICENSE](LICENSE).
