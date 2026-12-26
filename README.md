# DocuQuery — Document Q&A Chatbot with Page Citations

A local Streamlit web app where you upload PDF documents, ask questions in plain English, and get grounded answers with exact file names and page citations.

> **Status:** Working MVP implemented — runs locally at `http://localhost:9555`.

## Key Features

- **Multi-PDF Upload** — Upload one or more text-based PDFs at once.
- **Session-Cached Indexing** — Documents are parsed and embedded once per unique upload set (`st.session_state`), so follow-up questions stay fast.
- **Overlapping Chunking** — Splits each page into 150-word chunks with a 30-word overlap so sentences spanning chunk boundaries aren't lost.
- **Semantic Search** — Uses `all-MiniLM-L6-v2` embeddings and normalized dot-product cosine similarity to find the top 4 most relevant chunks (`k = 4`).
- **Grounded Answers & Citations** — Prompts Google Gemini to answer **only** from the retrieved context, cite the file and page number, and reply `"I don't know based on these documents."` when the answer isn't there.
- **Source Verification** — Includes an expandable **"Text used"** panel beneath each answer showing the exact retrieved chunks and page numbers.
- **Local-Only Hosting** — Bound to `localhost:9555` with Streamlit usage stats disabled.

## Workflow Diagram

```mermaid
flowchart TD
    subgraph Indexing["1. Document Indexing (src/ingest.py)"]
        A["Upload PDFs (Streamlit UI)"] --> B["Extract Text Page by Page (pypdf)"]
        B --> C["Split into Overlapping Chunks (150 words, 30 overlap)"]
        C --> D["Generate Normalized Embeddings (all-MiniLM-L6-v2)"]
        D --> E["Cache Chunks and Vectors in Session State"]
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
├── .gitignore             # Ignores .env, venv/, PDFs, cache files, and local docs
├── LICENSE
├── README.md
└── requirements.txt       # Python dependencies
```

## Tech Stack

- **UI:** `streamlit` (local hosting at `http://localhost:9555`)
- **PDF Parsing:** `pypdf`
- **Embeddings & Search:** `sentence-transformers` (`all-MiniLM-L6-v2`) and `numpy`
- **LLM:** Google Gemini API (`google-genai`)
- **Configuration:** `python-dotenv`

## Getting Started

### 1. Prerequisites

- Python **3.10+**
- A Gemini API key from Google AI Studio (check its free-tier limits and data terms)

### 2. Create a Virtual Environment and Install Dependencies

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your API key and a current Gemini model name:

```env
GEMINI_API_KEY=your_key
GEMINI_MODEL=model_name_here
```

### 4. Run the App

```bash
streamlit run app.py
```

Open `http://localhost:9555` in your browser. Press `Ctrl+C` in the terminal to stop the server.

## Default Configuration & Parameters

| Parameter | Value | Where | Purpose |
| --- | --- | --- | --- |
| `address` | `"localhost"` | `.streamlit/config.toml` | Restricts access to your computer |
| `port` | `9555` | `.streamlit/config.toml` | Local port for the web app |
| `gatherUsageStats` | `false` | `.streamlit/config.toml` | Disables Streamlit telemetry |
| `size` | `150` words | `src/ingest.py` | Words per text chunk |
| `overlap` | `30` words | `src/ingest.py` | Shared words between adjacent chunks |
| `embedder` | `all-MiniLM-L6-v2` | `src/ingest.py` | Embedding model downloaded on first run |
| `k` | `4` chunks | `src/answer.py` | Closest chunks sent as context to Gemini |

Each question is answered independently (no multi-turn conversation memory yet).

## Privacy & Safety Notes

- The web server runs **only on your local machine** (`localhost:9555`), so other devices on your network cannot open it.
- **Internet is still required:** the embedding model downloads once from Hugging Face on first run, and your question plus the matching PDF chunks are sent to the Google Gemini API.
- **Use only non-private documents**, and never commit your `.env` file or API key.

## Troubleshooting

- **`KeyError: 'GEMINI_API_KEY'`:** Ensure `.env` exists in the project root folder with `GEMINI_API_KEY` set.
- **Model not found:** Copy a current model name from Google AI Studio into `GEMINI_MODEL` in `.env`.
- **No text found:** The uploaded PDF may be a scanned image without selectable text and would require OCR.
- **Slow first run:** The `all-MiniLM-L6-v2` embedding model is being downloaded and cached locally.

## Testing Tips

To evaluate accuracy on your own PDFs:

1. Prepare 20 questions (15 answerable from your PDFs and 5 not covered in them).
2. Track how often the right page is retrieved, how often the answer is correct, and how often the app correctly responds `"I don't know based on these documents."` on unanswered questions.
3. Experiment with chunk sizes (e.g., `100` vs. `200`) and `k` values (e.g., `3` vs. `6`) to compare citation accuracy.

## Future Improvements

- Multi-turn chat memory
- OCR support for scanned PDFs
- Persistent saved index / vector database

## License

See [LICENSE](LICENSE).
