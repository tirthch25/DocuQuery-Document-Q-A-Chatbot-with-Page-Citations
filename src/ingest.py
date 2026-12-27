import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader, PdfWriter
from sentence_transformers import SentenceTransformer

load_dotenv()

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
INDEX_DIR = Path("index_cache")
OCR_PROMPT = (
    "Transcribe all visible text on this PDF page accurately. "
    "Output only the extracted text, preserving reading order. "
    "Do not add commentary or summaries. If there is no readable text, return an empty string."
)

embedder = SentenceTransformer(EMBEDDING_MODEL)


def chunk_text(text, size=150, overlap=30):
    words = text.split()
    step = size - overlap
    return [
        " ".join(words[i:i + size])
        for i in range(0, max(len(words) - overlap, 1), step)
        if words
    ]


def ocr_pdf_page(page, client=None):
    """Extract text from a single scanned PDF page using Gemini Vision."""
    api_key = os.environ.get("GEMINI_API_KEY")
    model = os.environ.get("GEMINI_MODEL")
    if not api_key or not model:
        raise ValueError(
            "Scanned PDF page detected, but GEMINI_API_KEY or GEMINI_MODEL is not set in .env."
        )

    writer = PdfWriter()
    writer.add_page(page)
    buffer = io.BytesIO()
    writer.write(buffer)

    if client is None:
        client = genai.Client(api_key=api_key)

    reply = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(
                data=buffer.getvalue(),
                mime_type="application/pdf",
            ),
            OCR_PROMPT,
        ],
    )
    return (reply.text or "").strip()


def _read_file_bytes(f):
    if hasattr(f, "getvalue"):
        return f.getvalue()
    pos = f.tell()
    data = f.read()
    f.seek(pos)
    return data


def compute_index_id(files, size=150, overlap=30):
    """Build a deterministic ID from file names, content hashes, and chunk settings."""
    hasher = hashlib.sha256()
    hasher.update(f"{EMBEDDING_MODEL}|{size}|{overlap}".encode("utf-8"))
    entries = []
    for f in files:
        file_hash = hashlib.sha256(_read_file_bytes(f)).hexdigest()
        entries.append((f.name, file_hash))
    for name, file_hash in sorted(entries):
        hasher.update(f"|{name}:{file_hash}".encode("utf-8"))
    return hasher.hexdigest()[:16]


def save_index(
    index_id,
    chunks,
    vectors,
    file_names=None,
    ocr_pages=0,
    index_dir=INDEX_DIR,
):
    """Save chunks (JSON) and normalized vectors (compressed NPZ) to disk."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": index_id,
        "files": sorted(set(file_names or [c["file"] for c in chunks])),
        "chunk_count": len(chunks),
        "ocr_pages": ocr_pages,
        "model": EMBEDDING_MODEL,
        "chunks": chunks,
    }
    meta_path = index_dir / f"{index_id}.json"
    vec_path = index_dir / f"{index_id}.npz"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(vec_path, vectors=np.asarray(vectors, dtype=np.float32))


def load_index(index_id, index_dir=INDEX_DIR):
    """Load saved (chunks, vectors) from disk, or return None if missing/invalid."""
    index_dir = Path(index_dir)
    meta_path = index_dir / f"{index_id}.json"
    vec_path = index_dir / f"{index_id}.npz"
    if not (meta_path.exists() and vec_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(vec_path, allow_pickle=False) as data:
            vectors = np.asarray(data["vectors"], dtype=np.float32)
        chunks = meta["chunks"]
        if len(chunks) != len(vectors):
            return None
        return chunks, vectors
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def list_saved_indexes(index_dir=INDEX_DIR):
    """Return metadata summaries for all valid saved indexes, newest first."""
    index_dir = Path(index_dir)
    if not index_dir.exists():
        return []
    items = []
    for meta_path in sorted(
        index_dir.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        vec_path = meta_path.with_suffix(".npz")
        if not vec_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            items.append(
                {
                    "id": meta["id"],
                    "files": meta.get("files", []),
                    "chunk_count": meta.get("chunk_count", len(meta.get("chunks", []))),
                    "ocr_pages": meta.get("ocr_pages", 0),
                }
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return items


def delete_saved_index(index_id, index_dir=INDEX_DIR):
    """Delete a saved index's JSON and NPZ files from disk."""
    index_dir = Path(index_dir)
    for suffix in (".json", ".npz"):
        path = index_dir / f"{index_id}{suffix}"
        if path.exists():
            path.unlink()


def build_index_with_stats(files, size=150, overlap=30, use_ocr=True):
    """Extract text (falling back to Gemini OCR on blank pages) and embed chunks."""
    chunks = []
    ocr_pages = 0
    ocr_client = None

    for f in files:
        if hasattr(f, "seek"):
            f.seek(0)
        for number, page in enumerate(PdfReader(f).pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            if not raw_text and use_ocr:
                if ocr_client is None:
                    api_key = os.environ.get("GEMINI_API_KEY")
                    if not api_key:
                        raise ValueError(
                            "Scanned PDF page detected, but GEMINI_API_KEY is not set in .env."
                        )
                    ocr_client = genai.Client(api_key=api_key)
                raw_text = ocr_pdf_page(page, client=ocr_client)
                if raw_text:
                    ocr_pages += 1
            for text in chunk_text(raw_text, size=size, overlap=overlap):
                chunks.append({"text": text, "file": f.name, "page": number})

    if not chunks:
        if use_ocr:
            raise ValueError("No readable text found, even after running Gemini OCR.")
        raise ValueError("No text found. The PDF may be a scanned image. Enable OCR and try again.")
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, vectors, ocr_pages


def build_index(files, size=150, overlap=30, use_ocr=True):
    chunks, vectors, _ = build_index_with_stats(
        files, size=size, overlap=overlap, use_ocr=use_ocr
    )
    return chunks, vectors


def load_or_build_index(
    files,
    size=150,
    overlap=30,
    use_ocr=True,
    index_dir=INDEX_DIR,
):
    """Return (chunks, vectors, from_cache, index_id, ocr_pages)."""
    index_id = compute_index_id(files, size=size, overlap=overlap)
    cached = load_index(index_id, index_dir=index_dir)
    if cached is not None:
        meta_path = Path(index_dir) / f"{index_id}.json"
        ocr_pages = 0
        try:
            ocr_pages = json.loads(meta_path.read_text(encoding="utf-8")).get("ocr_pages", 0)
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        return cached[0], cached[1], True, index_id, ocr_pages

    chunks, vectors, ocr_pages = build_index_with_stats(
        files, size=size, overlap=overlap, use_ocr=use_ocr
    )
    save_index(
        index_id,
        chunks,
        vectors,
        file_names=[f.name for f in files],
        ocr_pages=ocr_pages,
        index_dir=index_dir,
    )
    return chunks, vectors, False, index_id, ocr_pages
