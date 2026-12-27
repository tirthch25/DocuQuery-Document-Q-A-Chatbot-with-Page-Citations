<div align="center">

# DocuQuery

### Document Q&A Chatbot with Exact Page Citations

Upload one or more PDFs, ask questions in plain English, and get grounded answers backed by exact **file names**, **page numbers**, and **source passages** — running locally on your machine.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemini API](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![License](https://img.shields.io/github/license/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations?style=flat-square)](LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations?style=flat-square)](https://github.com/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations/commits/main)
[![Repo Size](https://img.shields.io/github/repo-size/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations?style=flat-square)](https://github.com/tirthch25/DocuQuery-Document-Q-A-Chatbot-with-Page-Citations)

**[Features](#-key-features)** · **[Workflow](#-workflow)** · **[Sample Output](#-sample-output)** · **[Quick Start](#-quick-start)** · **[Configuration](#-configuration)** · **[Troubleshooting](#-troubleshooting)** · **[Roadmap](#-roadmap)**

</div>

---

## Key Features

| Feature | What it does |
| --- | --- |
| **Multi-PDF Upload** | Upload one or more text-based PDFs simultaneously from the browser. |
| **Persistent Saved Index** | Saves extracted chunks (JSON) and normalized vectors (compressed NPZ) to `index_cache/` so previously indexed PDFs load instantly across sessions without re-embedding. |
| **Session-Cached Index** | Parses and embeds uploaded files once per unique content hash (SHA-256) in `st.session_state` so follow-up questions stay fast. |
| **Overlapping Chunking** | Splits pages into 150-word chunks with a 30-word overlap so sentences across boundaries stay intact. |
| **Semantic Vector Search** | Computes normalized `all-MiniLM-L6-v2` embeddings and ranks the top `k = 4` chunks via dot product (cosine similarity). |
| **Grounded Citations** | Instructs Gemini to answer **only** from the retrieved text, cite file + page, and refuse to guess when missing. |
| **Multi-turn Chat Memory** | Keeps conversation history per upload set and resolves short follow-up questions with the previous turn while staying strictly grounded. |
| **Expandable Source View** | Shows every retrieved chunk and its exact file/page under **"Text used"** for quick fact-checking. |
| **Local-Only Server** | Bound strictly to `localhost:9555` with Streamlit telemetry disabled. |

---

## Workflow

### RAG Pipeline Flowchart

```mermaid
flowchart TD
    subgraph Indexing["1. Document Indexing (src/ingest.py)"]
        A["Upload PDFs (Streamlit UI)"] --> B["Extract Text Page by Page (pypdf)"]
        B --> C["Split into Overlapping Chunks (150 words, 30 overlap)"]
        C --> D["Generate Normalized Embeddings (all-MiniLM-L6-v2)"]
        D --> E["Save to index_cache/ (JSON + NPZ) & Session State"]
    end

    subgraph QA["2. Question Answering (src/answer.py)"]
        F["User Asks a Question"] --> G["Embed Question (all-MiniLM-L6-v2)"]
        G --> H["Cosine Similarity Search (dot product)"]
        E --> H
        H --> I["Select Top 4 Matching Chunks (k = 4)"]
        I --> J["Send Context and Question to Google Gemini API"]
        J --> K["Display Answer with File and Page Citations"]
        I --> L["Show Retrieved Passages in 'Text used' Expander"]
    end
```

### Request Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit (app.py)
    participant Ingest as src/ingest.py
    participant Answer as src/answer.py
    participant Gemini as Google Gemini API

    User->>UI: Upload PDF file(s)
    UI->>Ingest: build_index(files)
    Ingest-->>UI: chunks, normalized vectors (cached in session_state)
    User->>UI: Submit question
    UI->>Answer: answer(question, chunks, vectors)
    Answer->>Answer: search() top k=4 chunks by dot product
    Answer->>Gemini: Context + Question + strict grounding rules
    Gemini-->>Answer: Cited answer (or "I don't know...")
    Answer-->>UI: answer text, source chunks
    UI-->>User: Render answer + expandable "Text used" citations
```

---

## Sample Output

Verified against sample handbook passages using `all-MiniLM-L6-v2` retrieval and `gemini-2.5-flash`:

> **Question (answerable):** *What is the minimum attendance for exams?*
>
> **Answer:** The minimum attendance required to sit for final exams is 75 percent `(handbook.pdf, page 5)`.
>
> **Top retrieved source:** `handbook.pdf, page 5`

> **Question (not in document):** *What is the parking fee for bicycles?*
>
> **Answer:** `I don't know based on these documents.`

---

## Project Structure

```text
DocuQuery-Document-Q-A-Chatbot-with-Page-Citations/
├── .streamlit/
│   └── config.toml        # Local-only Streamlit config (localhost:9555)
├── src/
│   ├── ingest.py          # PDF text extraction, chunking, and embedding index
│   └── answer.py          # Similarity search and Gemini answer generation
├── app.py                 # Streamlit chat interface
├── .env.example           # Environment variable template
├── .gitignore             # Ignores .env, venv/, PDFs, index_cache/, and local docs
├── LICENSE
├── README.md
└── requirements.txt       # Python dependencies
```

---

## Quick Start

### 1. Prerequisites

- Python **3.10+** (verified on Python **3.14**)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/) (review its free limits and data terms)

### 2. Set up the environment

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

### 3. Add your API key and model name

Open `.env` and fill in your credentials (verified working with `gemini-2.5-flash`):

```env
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-2.5-flash
```

### 4. Launch locally

```bash
streamlit run app.py
```

Open **`http://localhost:9555`** in your browser. Press `Ctrl+C` to stop the server.

---

## Configuration

<details>
<summary><b>View default parameters and tuning options</b></summary>

| Parameter | Default | Location | Purpose |
| --- | --- | --- | --- |
| `address` | `"localhost"` | `.streamlit/config.toml` | Restricts access to your computer |
| `port` | `9555` | `.streamlit/config.toml` | Local port for the Streamlit app |
| `gatherUsageStats` | `false` | `.streamlit/config.toml` | Disables Streamlit telemetry |
| `size` | `150` words | `src/ingest.py` | Words per text chunk |
| `overlap` | `30` words | `src/ingest.py` | Shared words between adjacent chunks |
| `embedder` | `all-MiniLM-L6-v2` | `src/ingest.py` | Embedding model downloaded on first run |
| `k` | `4` chunks | `src/answer.py` | Top chunks passed to Gemini as context |

</details>

<details>
<summary><b>Tech Stack</b></summary>

- **Frontend / App Server:** `streamlit`
- **PDF Text Extraction:** `pypdf`
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Similarity:** `numpy` (normalized dot product)
- **LLM Generation:** `google-genai` (Google Gemini API)
- **Environment Config:** `python-dotenv`

</details>

---

## Privacy & Safety

- **Local hosting only:** The app binds to `localhost:9555` so other devices on your network cannot reach it.
- **Network usage:** Internet is still required once to download the `all-MiniLM-L6-v2` embedding model from Hugging Face, and each question sends your question + the top matching PDF chunks to the Google Gemini API.
- **Secrets protection:** Never commit `.env` or API keys — `.env`, `venv/`, `*.pdf`, and `index_cache/` are excluded via `.gitignore`.
- **Document sensitivity:** Use only non-private documents with external APIs.

---

## Troubleshooting

<details>
<summary><b>Common errors and fixes</b></summary>

- **`KeyError: 'GEMINI_API_KEY'`** — Confirm `.env` exists in the project root folder and defines `GEMINI_API_KEY`.
- **Model not found** — Copy an active model name from Google AI Studio (e.g., `gemini-2.5-flash`) into `GEMINI_MODEL` in `.env`.
- **`No text found. The PDF may be a scanned image.`** — Scanned/image-only PDFs contain no selectable text and require OCR before indexing.
- **Slow first run** — The `all-MiniLM-L6-v2` embedding model (~90 MB) downloads and caches on the first run; subsequent runs load in ~1 second.

</details>

---

## Evaluation Tips

To benchmark accuracy on your own PDFs:

1. Write **20 questions** — 15 answerable from the uploaded PDFs and 5 not covered in them.
2. Score:
   - Right page retrieved (out of 15)
   - Right answer (out of 15)
   - Replied `"I don't know based on these documents."` (out of 5)
3. Compare chunk sizes (`100` vs `150` vs `200`) and retrieval counts (`k = 3` vs `4` vs `6`) to tune citation quality.

---

## Roadmap

- [x] PDF text extraction & overlapping chunking (`src/ingest.py`)
- [x] Normalized embeddings & cosine similarity search (`src/answer.py`)
- [x] Grounded Gemini answers with file and page citations (`gemini-2.5-flash`)
- [x] Local Streamlit chat UI with expandable source passages (`app.py`, port `9555`)
- [x] Live smoke tests for chunking, retrieval, grounding, and refusal behavior
- [x] Multi-turn conversation memory (with `"Clear chat"` and follow-up retrieval)
- [ ] OCR support for scanned PDFs
- [x] Persistent saved index (`index_cache/` with safe JSON + compressed NPZ storage and sidebar loader)

---

## License

Released under the terms in [LICENSE](LICENSE).
