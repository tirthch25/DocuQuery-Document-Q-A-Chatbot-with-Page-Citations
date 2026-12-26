from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(text, size=150, overlap=30):
    words = text.split()
    step = size - overlap
    return [
        " ".join(words[i:i + size])
        for i in range(0, max(len(words) - overlap, 1), step)
        if words
    ]


def build_index(files):
    chunks = []
    for f in files:
        for number, page in enumerate(PdfReader(f).pages, start=1):
            for text in chunk_text(page.extract_text() or ""):
                chunks.append({"text": text, "file": f.name, "page": number})
    if not chunks:
        raise ValueError("No text found. The PDF may be a scanned image.")
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, vectors
