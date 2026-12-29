import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader, PdfWriter
from sentence_transformers import SentenceTransformer

load_dotenv()

DEFAULT_CHUNK_SIZE = 100
DEFAULT_CHUNK_OVERLAP = 20
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
INDEX_DIR = Path("index_cache")
MIN_WORDS_FOR_TEXT_PAGE = 20
MAX_FILE_SIZE_MB = 25
MAX_PAGES_PER_FILE = 100
OCR_RETRIES = 3
OCR_PROMPT = (
    "Transcribe all visible text on this PDF page accurately. "
    "Output only the extracted text, preserving reading order. "
    "Do not add commentary or summaries. If there is no readable text, return an empty string."
)

embedder = SentenceTransformer(EMBEDDING_MODEL)


def chunk_text(text, size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_CHUNK_OVERLAP):
    words = text.split()
    step = size - overlap
    return [
        " ".join(words[i:i + size])
        for i in range(0, max(len(words) - overlap, 1), step)
        if words
    ]


def should_run_ocr(raw_text, min_words=MIN_WORDS_FOR_TEXT_PAGE):
    """Return True when extracted text is too short (blank or scan with just a header)."""
    return len((raw_text or "").split()) < min_words


def ocr_pdf_page(page, client=None, retries=OCR_RETRIES, wait_seconds=2.0):
    """Extract text from a single scanned PDF page using Gemini Vision with retries."""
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
    page_bytes = buffer.getvalue()

    if client is None:
        client = genai.Client(api_key=api_key)

    last_error = None
    for attempt in range(1, max(retries, 1) + 1):
        try:
            reply = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(
                        data=page_bytes,
                        mime_type="application/pdf",
                    ),
                    OCR_PROMPT,
                ],
            )
            return (reply.text or "").strip()
        except Exception as exc:
            last_error = exc
            if attempt >= retries:
                break
            msg = str(exc)
            match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.I)
            sleep_for = (
                float(match.group(1)) + 1.0 if match else wait_seconds * attempt
            )
            time.sleep(min(sleep_for, 30.0))

    raise RuntimeError(f"OCR failed after {retries} attempts: {last_error}")


def _read_file_bytes(f):
    if hasattr(f, "getvalue"):
        return f.getvalue()
    pos = f.tell()
    data = f.read()
    f.seek(pos)
    return data


def validate_pdf_limits(
    files,
    max_file_size_mb=MAX_FILE_SIZE_MB,
    max_pages_per_file=MAX_PAGES_PER_FILE,
):
    """Validate file sizes and page counts before expensive OCR/embedding work."""
    max_bytes = max_file_size_mb * 1024 * 1024
    readers = []
    for f in files:
        data = _read_file_bytes(f)
        size_mb = len(data) / (1024 * 1024)
        if len(data) > max_bytes:
            raise ValueError(
                f"{f.name} is {size_mb:.1f} MB, exceeding the {max_file_size_mb} MB limit."
            )
        reader = PdfReader(io.BytesIO(data))
        page_count = len(reader.pages)
        if page_count > max_pages_per_file:
            raise ValueError(
                f"{f.name} has {page_count} pages, exceeding the {max_pages_per_file}-page limit."
            )
        readers.append((f.name, reader))
    return readers


def compute_index_id(
    files,
    size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_CHUNK_OVERLAP,
    use_ocr=True,
    min_words=MIN_WORDS_FOR_TEXT_PAGE,
):
    """Build a deterministic ID from file names, content hashes, chunk settings, and OCR mode."""
    hasher = hashlib.sha256()
    ocr_key = f"{int(bool(use_ocr))}:{min_words}" if use_ocr else "0"
    hasher.update(f"{EMBEDDING_MODEL}|{size}|{overlap}|{ocr_key}".encode("utf-8"))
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
    use_ocr=True,
    ocr_failed_pages=None,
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
        "ocr_failed_pages": ocr_failed_pages or [],
        "use_ocr": bool(use_ocr),
        "model": EMBEDDING_MODEL,
        "chunks": chunks,
    }
    meta_path = index_dir / f"{index_id}.json"
    vec_path = index_dir / f"{index_id}.npz"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(vec_path, vectors=np.asarray(vectors, dtype=np.float32))


def get_index_metadata(index_id, index_dir=INDEX_DIR):
    """Return saved metadata dict without chunks, or empty dict if unavailable."""
    meta_path = Path(index_dir) / f"{index_id}.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {k: v for k, v in meta.items() if k != "chunks"}
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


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
                    "ocr_failed_pages": meta.get("ocr_failed_pages", []),
                    "use_ocr": meta.get("use_ocr", True),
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


def build_index_with_stats(
    files,
    size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_CHUNK_OVERLAP,
    use_ocr=True,
    min_words=MIN_WORDS_FOR_TEXT_PAGE,
    max_file_size_mb=MAX_FILE_SIZE_MB,
    max_pages_per_file=MAX_PAGES_PER_FILE,
    progress_callback=None,
    ocr_fn=ocr_pdf_page,
):
    """Extract text (using OCR on blank/low-word pages with retries) and embed chunks."""
    readers = validate_pdf_limits(
        files,
        max_file_size_mb=max_file_size_mb,
        max_pages_per_file=max_pages_per_file,
    )
    total_pages = sum(len(reader.pages) for _, reader in readers)
    done_pages = 0
    chunks = []
    ocr_pages = 0
    failed_pages = []
    ocr_client = None

    for name, reader in readers:
        for number, page in enumerate(reader.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            ran_ocr = False
            if use_ocr and should_run_ocr(raw_text, min_words=min_words):
                if ocr_fn is ocr_pdf_page and ocr_client is None:
                    api_key = os.environ.get("GEMINI_API_KEY")
                    model = os.environ.get("GEMINI_MODEL")
                    if not api_key or not model:
                        failed_pages.append(
                            {
                                "file": name,
                                "page": number,
                                "error": "GEMINI_API_KEY or GEMINI_MODEL is not set in .env.",
                            }
                        )
                        ocr_client = False
                    else:
                        ocr_client = genai.Client(api_key=api_key)
                if ocr_client is not False:
                    ran_ocr = True
                    try:
                        ocr_text = ocr_fn(page, client=ocr_client)
                        if len(ocr_text.split()) >= len(raw_text.split()) and ocr_text:
                            raw_text = ocr_text
                            ocr_pages += 1
                    except Exception as exc:
                        failed_pages.append(
                            {"file": name, "page": number, "error": str(exc)}
                        )

            for text in chunk_text(raw_text, size=size, overlap=overlap):
                chunks.append({"text": text, "file": name, "page": number})

            done_pages += 1
            if progress_callback is not None:
                action = "OCR" if ran_ocr else "read"
                progress_callback(
                    done_pages,
                    total_pages,
                    f"Processed {name}, page {number} ({action}) — {done_pages}/{total_pages}",
                )

    if not chunks:
        if use_ocr and failed_pages:
            first_err = failed_pages[0]["error"]
            raise ValueError(
                f"No readable text found and OCR failed on {len(failed_pages)} page(s): {first_err}"
            )
        if use_ocr:
            raise ValueError("No readable text found, even after running Gemini OCR.")
        raise ValueError(
            "No text found. The PDF may be a scanned image. Enable OCR and try again."
        )

    if progress_callback is not None:
        progress_callback(total_pages, total_pages, "Generating embeddings...")
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, vectors, ocr_pages, failed_pages


def build_index(
    files,
    size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_CHUNK_OVERLAP,
    use_ocr=True,
):
    chunks, vectors, _, _ = build_index_with_stats(
        files, size=size, overlap=overlap, use_ocr=use_ocr
    )
    return chunks, vectors


def load_or_build_index(
    files,
    size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_CHUNK_OVERLAP,
    use_ocr=True,
    min_words=MIN_WORDS_FOR_TEXT_PAGE,
    progress_callback=None,
    index_dir=INDEX_DIR,
):
    """Return (chunks, vectors, from_cache, index_id, ocr_pages)."""
    index_id = compute_index_id(
        files, size=size, overlap=overlap, use_ocr=use_ocr, min_words=min_words
    )
    cached = load_index(index_id, index_dir=index_dir)
    if cached is not None:
        meta = get_index_metadata(index_id, index_dir=index_dir)
        return cached[0], cached[1], True, index_id, meta.get("ocr_pages", 0)

    chunks, vectors, ocr_pages, failed_pages = build_index_with_stats(
        files,
        size=size,
        overlap=overlap,
        use_ocr=use_ocr,
        min_words=min_words,
        progress_callback=progress_callback,
    )
    save_index(
        index_id,
        chunks,
        vectors,
        file_names=[f.name for f in files],
        ocr_pages=ocr_pages,
        use_ocr=use_ocr,
        ocr_failed_pages=failed_pages,
        index_dir=index_dir,
    )
    return chunks, vectors, False, index_id, ocr_pages
