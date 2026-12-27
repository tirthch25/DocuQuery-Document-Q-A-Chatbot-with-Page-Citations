<div align="center">

# DocuQuery

### Document Q&A Chatbot with Exact Page Citations, OCR & Persistent Caching

Upload text-based **or scanned** PDFs, ask multi-turn questions in plain English, and get grounded answers backed by exact **file names**, **page numbers**, and **source passages** — hosted locally on your machine with instant cross-session index reuse.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemini API](https://img.shields.io/badge/LLM%20%26%20OCR-Google%20Gemini-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![License](https://img.shields.io/github/license/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations?style=flat-square)](LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations?style=flat-square)](https://github.com/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations/commits/main)
[![Repo Size](https://img.shields.io/github/repo-size/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations?style=flat-square)](https://github.com/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations)

**[Features](#-key-features)** · **[Workflow](#-workflow)** · **[Verified Demos](#-verified-demos)** · **[Architecture](#-architecture)** · **[Quick Start](#-quick-start)** · **[Configuration](#-configuration)** · **[Troubleshooting](#-troubleshooting)** · **[Roadmap](#-roadmap)**

</div>

---

## Key Features

| Feature | How it helps |
| --- | --- |
| **Multi-PDF Upload** | Upload one or multiple PDFs together and ask questions across all of them. |
| **Gemini Vision OCR Fallback** | Automatically transcribes blank/scanned pages using Gemini Vision — normal text pages stay 100% local and free. |
| **Persistent Saved Indexes** | Saves chunks (`JSON`) and normalized vectors (compressed `NPZ`) in `index_cache/` using SHA-256 content hashes so PDFs load instantly across sessions without re-embedding or re-running OCR. |
| **Saved Indexes Sidebar** | Browse, **Load**, or **Delete** previously indexed PDFs directly from the sidebar without re-uploading. |
| **Overlapping Chunking** | Splits each page into 150-word chunks with a 30-word overlap so sentences spanning boundaries stay intact. |
| **Semantic Vector Search** | Embeds text with `all-MiniLM-L6-v2` and retrieves the top `k = 4` chunks via normalized dot product (cosine similarity). |
| **Multi-turn Chat Memory** | Keeps the last 3 turns in prompt context and pairs short follow-up questions (≤ 8 words) with the previous question for better retrieval, with a one-click **Clear chat** button. |
| **Grounded Citations & Refusal** | Instructs Gemini to answer **only** from retrieved context, cite file + page, and reply `"I don't know based on these documents."` when missing. |
| **Expandable Source View** | Every answer includes a **"Text used"** expander showing the exact chunks, file names, and page numbers. |
| **Local-Only Hosting** | Bound strictly to `localhost:9555` with Streamlit usage stats disabled and zero extra vector DB dependencies. |

---

## Workflow

How DocuQuery works from **PDF upload** to **cited answer**:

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
        B{"Already Cached?"}:::check
        C["Extract Text (pypdf) or Gemini OCR"]:::ai
        D["Split into 150-Word Chunks (30 Overlap)"]:::step
        E["Create Embeddings (all-MiniLM-L6-v2)"]:::ai
        F[("Save to index_cache/ (JSON + NPZ)")]:::store
    end

    subgraph S2["2. Understand & Search"]
        G(["Ask a Question"]):::user
        H["Add Previous Question (if Follow-up)"]:::step
        I["Find Top 4 Matching Chunks"]:::step
    end

    subgraph S3["3. Answer with Citations"]
        J["Send Chunks + Last 3 Turns to Gemini"]:::ai
        K{"In the PDF?"}:::check
        L(["Cited Answer + 'Text used' Proof"]):::good
        M(["Reply: 'I don't know based on these documents.'"]):::safe
    end

    A --> B
    B -- "No (first time)" --> C --> D --> E --> F
    B -- "Yes (instant)" --> I
    F --> I

    G --> H --> I --> J --> K
    K -- "Yes" --> L
    K -- "No" --> M
```

> **In short:** PDFs are read once (with automatic Gemini OCR for scanned pages) and cached locally. Each question searches the best 4 matching passages and returns a grounded answer with the exact file name, page number, and source text — or `"I don't know based on these documents."`

### Runtime Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI
    participant Ingest as Ingestion & OCR
    participant Cache as Local Cache
    participant Answer as Search & Memory
    participant Gemini as Gemini API

    rect rgb(236, 253, 245)
        Note over User,Cache: Step 1 — Load or Index PDFs
        User->>UI: Upload PDF(s) or click Load
        UI->>Ingest: Check SHA-256 index ID
        Ingest->>Cache: Already saved?
        alt Cache hit (fast)
            Cache-->>Ingest: Return saved chunks & vectors
        else Cache miss (first time)
            Ingest->>Ingest: Read text (pypdf)
            opt Scanned page & OCR enabled
                Ingest->>Gemini: Transcribe blank page (Vision OCR)
                Gemini-->>Ingest: Extracted page text
            end
            Ingest->>Ingest: Chunk (150w / 30w overlap) & embed
            Ingest->>Cache: Save JSON + NPZ to index_cache/
        end
        Ingest-->>UI: Ready to chat
    end

    rect rgb(239, 246, 255)
        Note over User,Gemini: Step 2 — Ask Questions & Get Citations
        User->>UI: Ask question (or follow-up)
        UI->>Answer: Pass question + last 3 turns
        Answer->>Answer: Expand short follow-up & find top 4 chunks
        Answer->>Gemini: Send 4 chunks + history + strict citation rules
        Gemini-->>Answer: Cited answer (or "I don't know...")
        Answer-->>UI: Answer + 4 source chunks
        UI-->>User: Display answer + expandable "Text used"
    end
```

---

## Verified Demos

All results below come from real local test runs using `all-MiniLM-L6-v2` and `gemini-2.5-flash`:

| Scenario | Input | Output |
| --- | --- | --- |
| **Cited Q&A** | *"What is the minimum attendance for exams?"* | `The minimum attendance required to sit for final exams is 75 percent (handbook.pdf, page 5).` *(Top source: `handbook.pdf, page 5`)* |
| **Grounded Refusal** | *"What is the parking fee for bicycles?"* | `I don't know based on these documents.` |
| **Multi-turn Follow-up** | Turn 1: *"What is the hostel curfew on weekdays?"* → Turn 2: *"And what about on weekends?"* | Turn 1: `10 PM (handbook.pdf, page 9).` → Turn 2: `The hostel curfew on weekends is extended to 11 PM (handbook.pdf, page 9).` |
| **Scanned PDF OCR** | Image-only PDF (`pypdf` extracted empty text) | Run 1: Transcribed `"Library Hours: Open Monday to Friday, 8 AM to 6 PM."` (`from_cache=False`, `ocr_pages=1`). Run 2: `from_cache=True`, `ocr_pages=1`. |

---

## Architecture

```text
DocuQuery-Document-Q-A-Chatbot-with-Page-Citations/
├── .streamlit/
│   └── config.toml        # Local-only Streamlit server config (localhost:9555)
├── src/
│   ├── ingest.py          # PDF parsing, Gemini OCR fallback, chunking, embeddings & disk cache
│   └── answer.py          # Follow-up query expansion, similarity search & grounded Gemini Q&A
├── app.py                 # Streamlit UI, Saved indexes sidebar, OCR toggle & chat history
├── .env.example           # Environment variable template (GEMINI_API_KEY, GEMINI_MODEL)
├── .gitignore             # Excludes .env, venv/, *.pdf, index_cache/, and local docs
├── LICENSE
├── README.md
└── requirements.txt       # Minimal Python dependency list (no vector DB required)
```

| Module | Key Functions | Responsibility |
| --- | --- | --- |
| **`app.py`** | `clear_chat`, `activate_saved_index`, `remove_saved_index` | Renders the upload panel, OCR toggle, **Saved indexes** sidebar, active status caption, and multi-turn chat interface. |
| **`src/ingest.py`** | `chunk_text`, `ocr_pdf_page`, `compute_index_id`, `save_index`, `load_index`, `list_saved_indexes`, `delete_saved_index`, `load_or_build_index` | Extracts text (with Gemini Vision OCR fallback for blank pages), embeds chunks, and manages safe `JSON` + `NPZ` caching in `index_cache/`. |
| **`src/answer.py`** | `search`, `build_search_query`, `format_history`, `answer` | Expands short follow-ups, ranks top-`k` chunks via dot product, formats recent chat history, and queries Gemini with strict citation rules. |

---

## Quick Start

### 1. Prerequisites

- **Python 3.10+** (verified on Python **3.14**)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/) (review its free-tier limits and data terms)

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

Fill in your Gemini API key and model name (verified with `gemini-2.5-flash`):

```env
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-2.5-flash
```

### 4. Run Locally

```bash
streamlit run app.py
```

Open **`http://localhost:9555`** in your browser. Press `Ctrl+C` in the terminal to stop the server.

---

## Configuration

<details>
<summary><b>View default parameters and tuning options</b></summary>

| Parameter | Default | Location | Purpose |
| --- | --- | --- | --- |
| `address` | `"localhost"` | `.streamlit/config.toml` | Restricts access to your computer |
| `port` | `9555` | `.streamlit/config.toml` | Local port for the web app |
| `gatherUsageStats` | `false` | `.streamlit/config.toml` | Disables Streamlit telemetry |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | `src/ingest.py` | Local embedding model (downloaded once) |
| `INDEX_DIR` | `index_cache` | `src/ingest.py` | Folder storing cached `JSON` + `NPZ` indexes |
| `size` | `150` words | `src/ingest.py` | Words per text chunk |
| `overlap` | `30` words | `src/ingest.py` | Overlapping words between adjacent chunks |
| `use_ocr` | `True` | `app.py` / `src/ingest.py` | Toggle Gemini Vision OCR for blank/scanned pages |
| `k` | `4` chunks | `src/answer.py` | Closest chunks passed to Gemini as context |
| `max_messages` | `6` (3 turns) | `src/answer.py` | Recent chat messages included in prompt context |

</details>

<details>
<summary><b>Tech Stack</b></summary>

- **UI & Server:** `streamlit`
- **PDF Processing:** `pypdf` (`PdfReader` + `PdfWriter` for single-page OCR)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Search & Storage:** `numpy` (normalized dot product + compressed `.npz`) & `json`
- **LLM & Vision OCR:** `google-genai` (Google Gemini API)
- **Config:** `python-dotenv`

</details>

<details>
<summary><b>Why no external vector database?</b></summary>

For personal/study PDF collections, storing normalized `float32` embeddings in compressed `NPZ` (`allow_pickle=False`) with chunk metadata in `JSON` keeps the project lightweight, safe, inspectable, and free of database setup or `pickle` security risks. Switching to a vector database (e.g., FAISS/Chroma/pgvector) is only needed at much larger scale.

</details>

---

## Privacy & Safety

- **Local hosting only:** Bound to `localhost:9555`, so other devices on your network cannot access the app.
- **External API usage:** On first run, `all-MiniLM-L6-v2` (~90 MB) downloads from Hugging Face. When answering questions, your question and the top matching chunks are sent to the Google Gemini API. When **OCR is enabled**, only blank/scanned pages are sent to Gemini Vision.
- **Secrets & cache protection:** `.env`, `venv/`, `*.pdf`, and `index_cache/` are excluded by `.gitignore` — never commit API keys or private PDFs.
- **Use non-private documents** with external APIs.

---

## Troubleshooting

<details>
<summary><b>Common errors and fixes</b></summary>

- **`KeyError: 'GEMINI_API_KEY'` / missing `.env`:** Ensure `.env` exists in the project root with both `GEMINI_API_KEY` and `GEMINI_MODEL` set.
- **Model not found:** Copy an active model name from Google AI Studio (e.g., `gemini-2.5-flash`) into `GEMINI_MODEL`.
- **`No text found. The PDF may be a scanned image.`:** Make sure **"Use Gemini OCR for scanned pages"** is checked and `.env` is configured.
- **Updated PDF not reflecting changes?** Indexes are keyed by SHA-256 content hash, so modified PDFs re-index automatically. You can also remove any cached entry using the trash icon in the **Saved indexes** sidebar.
- **Slow first run:** The `all-MiniLM-L6-v2` model downloads once on the first run; subsequent runs load from cache in ~1 second.

</details>

---

## Evaluation Tips

To measure accuracy on your own PDFs:

1. Prepare **20 questions** — 15 answerable from your documents and 5 not covered in them.
2. Score:
   - Right page retrieved (out of 15)
   - Right answer (out of 15)
   - Replied `"I don't know based on these documents."` (out of 5)
3. Experiment with chunk sizes (`100` / `150` / `200`) and retrieval counts (`k = 3` / `4` / `6`) to tune citation quality.

---

## Roadmap

- [x] PDF text extraction & overlapping chunking (`src/ingest.py`)
- [x] Normalized embeddings & cosine similarity search (`src/answer.py`)
- [x] Grounded Gemini answers with file and page citations (`gemini-2.5-flash`)
- [x] Local Streamlit chat UI with expandable source passages (`app.py`, port `9555`)
- [x] Multi-turn conversation memory with follow-up retrieval & `"Clear chat"`
- [x] Persistent saved index (`index_cache/` JSON + compressed NPZ) & sidebar loader
- [x] OCR support for scanned PDFs (Gemini Vision fallback, cached locally)

---

## License

Released under the terms in [LICENSE](LICENSE).
