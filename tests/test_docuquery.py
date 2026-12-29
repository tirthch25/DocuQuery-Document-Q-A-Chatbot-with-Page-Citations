import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import answer as ans  # noqa: E402
import ingest  # noqa: E402


class FakeFile(io.BytesIO):
    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name


def make_text_pdf(page_texts: list[str]) -> bytes:
    writer = PdfWriter()
    font_ref = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    for txt in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 50 700 Td ({txt}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# --- Chunking tests ---


def test_chunk_text_edge_cases():
    assert ingest.chunk_text("") == []
    assert ingest.chunk_text("   \n\t  ") == []
    assert ingest.chunk_text("one two three") == ["one two three"]


def test_chunk_text_overlap():
    words = " ".join(f"w{i}" for i in range(220))
    chunks = ingest.chunk_text(words, size=100, overlap=20)
    assert len(chunks) == 3
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert chunks[1].split()[-20:] == chunks[2].split()[:20]


# --- Caching tests ---


def test_compute_index_id_order_content_and_ocr_flags():
    f1 = FakeFile("a.pdf", b"alpha")
    f2 = FakeFile("b.pdf", b"beta")
    id_ab = ingest.compute_index_id([f1, f2], use_ocr=True)
    id_ba = ingest.compute_index_id([f2, f1], use_ocr=True)
    assert id_ab == id_ba

    id_mod = ingest.compute_index_id([FakeFile("a.pdf", b"alpha-2"), f2], use_ocr=True)
    assert id_mod != id_ab

    id_no_ocr = ingest.compute_index_id([f1, f2], use_ocr=False)
    assert id_no_ocr != id_ab

    id_min_words = ingest.compute_index_id([f1, f2], use_ocr=True, min_words=5)
    assert id_min_words != id_ab


def test_save_load_list_delete_index_round_trip(tmp_path):
    chunks = [{"text": "Attendance must be 75 percent.", "file": "h.pdf", "page": 2}]
    vectors = np.array([[0.6, 0.8]], dtype=np.float32)

    ingest.save_index(
        "idx1",
        chunks,
        vectors,
        file_names=["h.pdf"],
        ocr_pages=1,
        use_ocr=True,
        ocr_failed_pages=[{"file": "h.pdf", "page": 5, "error": "timeout"}],
        index_dir=tmp_path,
    )
    loaded = ingest.load_index("idx1", index_dir=tmp_path)
    assert loaded is not None
    assert loaded[0] == chunks
    assert np.allclose(loaded[1], vectors)

    meta = ingest.get_index_metadata("idx1", index_dir=tmp_path)
    assert meta["use_ocr"] is True
    assert meta["ocr_pages"] == 1
    assert len(meta["ocr_failed_pages"]) == 1
    assert "chunks" not in meta

    items = ingest.list_saved_indexes(index_dir=tmp_path)
    assert len(items) == 1 and items[0]["id"] == "idx1"

    ingest.delete_saved_index("idx1", index_dir=tmp_path)
    assert ingest.load_index("idx1", index_dir=tmp_path) is None
    assert ingest.list_saved_indexes(index_dir=tmp_path) == []


def test_load_index_handles_corrupt_file(tmp_path):
    (tmp_path / "bad.json").write_text("{not-json", encoding="utf-8")
    (tmp_path / "bad.npz").write_bytes(b"corrupt")
    assert ingest.load_index("bad", index_dir=tmp_path) is None


# --- OCR robustness tests ---


def test_should_run_ocr_threshold():
    assert ingest.should_run_ocr("", min_words=20) is True
    assert ingest.should_run_ocr("Header Page 2", min_words=20) is True
    assert ingest.should_run_ocr(" ".join(["word"] * 20), min_words=20) is False


def test_validate_pdf_limits():
    with pytest.raises(ValueError, match="limit"):
        ingest.validate_pdf_limits([FakeFile("big.pdf", b"x" * 2048)], max_file_size_mb=0.001)

    three_pages = make_text_pdf(["one", "two", "three"])
    with pytest.raises(ValueError, match="limit"):
        ingest.validate_pdf_limits([FakeFile("many.pdf", three_pages)], max_pages_per_file=2)


def test_single_page_ocr_failure_is_isolated(monkeypatch):
    p1 = " ".join(f"alpha{i}" for i in range(25))
    p3 = " ".join(f"gamma{i}" for i in range(25))
    pdf = make_text_pdf([p1, "Header Only", p3])
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    progress_calls = []

    def fail_ocr(page, client=None):
        raise RuntimeError("temporary error")

    chunks, vectors, ocr_pages, failed = ingest.build_index_with_stats(
        [FakeFile("mixed.pdf", pdf)],
        use_ocr=True,
        min_words=20,
        progress_callback=lambda d, t, m: progress_calls.append((d, t, m)),
        ocr_fn=fail_ocr,
    )
    assert ocr_pages == 0
    assert len(failed) == 1 and failed[0]["page"] == 2
    assert {c["page"] for c in chunks} == {1, 2, 3}
    assert len(chunks) == len(vectors)
    assert len(progress_calls) == 4


def test_ocr_pdf_page_retries_transient_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    page = PdfReader(io.BytesIO(make_text_pdf(["scan"]))).pages[0]
    calls = {"n": 0}

    def flaky_generate(**kwargs):
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("503 service unavailable")
        return SimpleNamespace(text="Recovered text")

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=flaky_generate))
    assert ingest.ocr_pdf_page(page, client=fake_client, retries=3, wait_seconds=0.01) == "Recovered text"
    assert calls["n"] == 2


# --- Citations tests ---


def test_validate_citations_filters_invalid_and_refusals():
    found = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    assert ans.validate_citations([2, 99, 0, -1, 2, True, "bad", "3"], found, "Answer") == [2, 3]
    assert ans.validate_citations([1, 2], found, ans.REFUSAL_TEXT) == []


def test_parse_structured_reply():
    text, ids = ans._parse_structured_reply('{"answer": "75%", "cited_sources": [1]}')
    assert text == "75%" and ids == [1]

    text2, ids2 = ans._parse_structured_reply("Plain text answer")
    assert text2 == "Plain text answer" and ids2 == []


# --- Follow-up handling tests ---


def test_build_search_query_and_format_history():
    history = [
        {"role": "user", "content": "What is the hostel curfew?"},
        {"role": "assistant", "content": "10 PM on weekdays."},
    ]
    assert ans.build_search_query("What about weekends?", history) == (
        "What is the hostel curfew? What about weekends?"
    )
    long_q = "Can you explain the full library borrowing rules for graduate students?"
    assert ans.build_search_query(long_q, history) == long_q
    assert ans.build_search_query("What about weekends?", []) == "What about weekends?"

    many = [{"role": "user", "content": f"m{i}"} for i in range(10)]
    assert len(ans.format_history(many, max_messages=6).splitlines()) == 6


def test_rewrite_followup_query_uses_llm_and_falls_back(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    history = [
        {"role": "user", "content": "What is MIT copyright policy?"},
        {"role": "assistant", "content": "It prohibits unlawful sharing."},
    ]
    assert ans.rewrite_followup_query("First question", []) == "First question"

    good_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                text="Does MIT copyright policy cover peer-to-peer sharing?"
            )
        )
    )
    assert (
        ans.rewrite_followup_query("Does it cover peer-to-peer?", history, client=good_client)
        == "Does MIT copyright policy cover peer-to-peer sharing?"
    )

    def broken_generate(**kwargs):
        raise RuntimeError("offline")

    bad_client = SimpleNamespace(models=SimpleNamespace(generate_content=broken_generate))
    fallback = ans.rewrite_followup_query("What about sharing?", history, client=bad_client)
    assert fallback == "What is MIT copyright policy? What about sharing?"


# --- Retrieval & BM25 tests ---


def test_bm25_and_hybrid_search_rescue_exact_keyword(monkeypatch):
    chunks = [
        {"text": "General campus policies and student conduct overview.", "file": "m.pdf", "page": 1},
        {"text": "Safe Ride shuttle phone number is 617-253-2997.", "file": "m.pdf", "page": 64},
        {"text": "Academic integrity rules for exams and coursework.", "file": "m.pdf", "page": 10},
    ]
    # Force flat dense scores so BM25 must break the tie
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    monkeypatch.setattr(
        ans.embedder,
        "encode",
        lambda texts, normalize_embeddings=True: np.array([[0.5, 0.0]], dtype=np.float32),
    )

    results = ans.search("Safe Ride phone number", chunks, vectors, k=2, hybrid=True, min_score=0.20)
    assert results[0]["page"] == 64

    # High threshold with no keyword match returns empty list
    empty = ans.search("zzzz unrelated xyzzy", chunks, vectors, k=2, hybrid=True, min_score=0.90)
    assert empty == []
