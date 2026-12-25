# DocuQuery — Document Q&A Chatbot with Page Citations

A local web app where you can upload PDF documents, ask questions in plain English, and get answers grounded in your documents with exact file and page citations.

> **Status:** Initial project structure only — implementation has not started yet.

## What We Are Going to Build

Finding a specific rule or detail in a long PDF (such as a college handbook or manual) takes time. DocuQuery will use **Retrieval-Augmented Generation (RAG)** to search your uploaded PDFs and answer questions based only on the retrieved text, showing the exact source file and page number for every answer.

### Planned Workflow

```text
PDF -> Page Text -> Overlapping Chunks -> Embeddings
Question -> Embedding -> Top Matching Chunks -> LLM -> Answer + Page Citations
```

## Planned Project Structure

```text
DocuQuery-Document-Q-A-Chatbot-with-Page-Citations/
├── .streamlit/
│   └── config.toml        # Local-only Streamlit configuration
├── src/
│   ├── ingest.py          # PDF text extraction, chunking, and embedding index
│   └── answer.py          # Similarity search and LLM answer generation
├── app.py                 # Streamlit chat interface
├── .env.example           # Environment variable template (API key & model name)
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt       # Python dependencies
```

## Planned Tech Stack

- **UI:** Streamlit (local hosting at `http://localhost:8501`)
- **PDF Parsing:** `pypdf`
- **Embeddings & Search:** `sentence-transformers` (`all-MiniLM-L6-v2`) & `numpy`
- **LLM:** Google Gemini API (`google-genai`)
- **Config:** `python-dotenv`

## Build Roadmap

1. **Setup** — Configure virtual environment, dependencies, `.env`, and local-only Streamlit settings.
2. **Ingestion (`src/ingest.py`)** — Extract page text from uploaded PDFs, split into overlapping chunks, and generate normalized embeddings.
3. **Retrieval & Answers (`src/answer.py`)** — Find the closest matching chunks using cosine similarity and generate grounded answers with file/page citations.
4. **Chat Interface (`app.py`)** — Build the Streamlit upload and Q&A screen with expandable source text and citations.
5. **Testing & Tuning** — Evaluate with answered and unanswered questions, and compare chunk sizes and retrieval counts (`k`).

## Future Ideas

- Conversation memory
- OCR support for scanned PDFs
- Persistent saved index / vector database

## License

See [LICENSE](LICENSE).
