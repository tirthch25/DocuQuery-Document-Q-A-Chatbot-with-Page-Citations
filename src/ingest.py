import hashlib
import json
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
INDEX_DIR = Path("index_cache")

embedder = SentenceTransformer(EMBEDDING_MODEL)


def chunk_text(text, size=150, overlap=30):
    words = text.split()
    step = size - overlap
    return [
        " ".join(words[i:i + size])
        for i in range(0, max(len(words) - overlap, 1), step)
        if words
    ]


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


def save_index(index_id, chunks, vectors, file_names=None, index_dir=INDEX_DIR):
    """Save chunks (JSON) and normalized vectors (compressed NPZ) to disk."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": index_id,
        "files": sorted(set(file_names or [c["file"] for c in chunks])),
        "chunk_count": len(chunks),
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


def build_index(files, size=150, overlap=30):
    chunks = []
    for f in files:
        if hasattr(f, "seek"):
            f.seek(0)
        for number, page in enumerate(PdfReader(f).pages, start=1):
            for text in chunk_text(page.extract_text() or "", size=size, overlap=overlap):
                chunks.append({"text": text, "file": f.name, "page": number})
    if not chunks:
        raise ValueError("No text found. The PDF may be a scanned image.")
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, vectors


def load_or_build_index(files, size=150, overlap=30, index_dir=INDEX_DIR):
    """Return (chunks, vectors, from_cache, index_id), reusing saved embeddings when possible."""
    index_id = compute_index_id(files, size=size, overlap=overlap)
    cached = load_index(index_id, index_dir=index_dir)
    if cached is not None:
        return cached[0], cached[1], True, index_id
    chunks, vectors = build_index(files, size=size, overlap=overlap)
    save_index(
        index_id,
        chunks,
        vectors,
        file_names=[f.name for f in files],
        index_dir=index_dir,
    )
    return chunks, vectors, False, index_id
