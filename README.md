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

### Full RAG + OCR + Cache Pipeline

```mermaid
flowchart TD
    subgraph Indexing["1. Document Indexing & Caching (src/ingest.py)"]
        A["Upload PDFs (Streamlit UI)"] --> B["Compute SHA-256 Index ID (names, bytes, chunk settings)"]
        B --> C{"Saved in index_cache/?"}
        C -- "Yes (cache hit)" --> H["Load Chunks (JSON) & Vectors (NPZ)"]
        C -- "No (cache miss)" --> D["Extract Text Page by Page (pypdf)"]
        D --> E{"Blank / scanned page?"}
        E -- "Yes + OCR enabled" --> F["Transcribe Page via Gemini Vision OCR"]
        E -- "No (text found)" --> G["Split into 150-word Chunks (30-word overlap)"]
        F --> G
        G --> I["Generate Normalized Embeddings (all-MiniLM-L6-v2)"]
        I --> J["Save Chunks & Vectors to index_cache/"]
        J --> H
    end

    subgraph QA["2. Multi-Turn Q&A (src/answer.py)"]
        K["User Asks Question"] --> L["Build Search Query (expand short follow-ups)"]
        L --> M["Embed Query (all-MiniLM-L6-v2)"]
        M --> N["Cosine Similarity Search (dot product)"]
        H --> N
        N --> O["Select Top 4 Matching Chunks (k = 4)"]
        O --> P["Send Context + Recent History + Question to Gemini"]
        P --> Q["Render Cited Answer (or 'I don't know...')"]
        O --> R["Show Retrieved Passages in 'Text used' Expander"]
    end
```

### Runtime Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit (app.py)
    participant Ingest as src/ingest.py
    participant Cache as index_cache/
    participant Answer as src/answer.py
    participant Gemini as Google Gemini API

    User->>UI: Upload PDF(s) or click "Load" in sidebar
    UI->>Ingest: load_or_build_index(files, use_ocr)
    Ingest->>Cache: Check <sha256_id>.json / .npz
    alt Cache hit
        Cache-->>Ingest: Return saved chunks, vectors, ocr_pages
    else Cache miss
        Ingest->>Ingest: pypdf text extraction
        opt Scanned/blank page & OCR enabled
            Ingest->>Gemini: Transcribe single-page PDF bytes
            Gemini-->>Ingest: Extracted page text
        end
        Ingest->>Ingest: Chunk & embed (all-MiniLM-L6-v2)
        Ingest->>Cache: Save JSON + compressed NPZ
    end
    Ingest-->>UI: Active index + status caption

    User->>UI: Ask question (or short follow-up)
    UI->>Answer: answer(question, chunks, vectors, history)
    Answer->>Answer: Expand short follow-up + top k=4 cosine search
    Answer->>Gemini: Context + recent history + strict grounding rules
    Gemini-->>Answer: Cited answer (or refusal)
    Answer-->>UI: Answer text + source chunks
    UI-->>User: Display reply + expandable "Text used" citations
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
