import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

sys.path.append("src")

from ingest import load_or_build_index
from answer import REFUSAL_TEXT, answer_with_citations, search


def load_questions(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            answerable = row["answerable"].strip().lower() == "true"
            expected_page = int(row["expected_page"]) if row["expected_page"].strip() else None
            keywords = [
                kw.strip()
                for kw in (row.get("expected_keywords") or "").split("|")
                if kw.strip()
            ]
            rows.append(
                {
                    "id": row["id"].strip(),
                    "question": row["question"].strip(),
                    "expected_page": expected_page,
                    "answerable": answerable,
                    "expected_keywords": keywords,
                }
            )
    return rows


def call_with_retry(fn, retries=5, wait_seconds=10):
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            if attempt < retries and ("429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg):
                match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.I)
                sleep_for = float(match.group(1)) + 2.0 if match else wait_seconds * attempt
                print(f"  Rate-limited; waiting {sleep_for:.1f}s (attempt {attempt}/{retries})...")
                time.sleep(sleep_for)
                continue
            raise


def evaluate(
    pdf_path,
    questions_path,
    size=100,
    overlap=20,
    k=4,
    hybrid=True,
    min_score=0.20,
    retrieval_only=False,
    delay=4.5,
):
    pdf_file = open(pdf_path, "rb")
    try:
        chunks, vectors, from_cache, index_id, ocr_pages = load_or_build_index(
            [pdf_file], size=size, overlap=overlap, use_ocr=False
        )
    finally:
        pdf_file.close()

    rows = load_questions(questions_path)
    answerable_total = 0
    unanswerable_total = 0
    retrieval_hits = 0
    answer_hits = 0
    refusal_hits = 0
    details = []

    for i, row in enumerate(rows, start=1):
        found = search(
            row["question"], chunks, vectors, k=k, hybrid=hybrid, min_score=min_score
        )
        found_pages = [c["page"] for c in found]
        if not retrieval_only:
            print(f"[{i}/{len(rows)}] Q{row['id']}: {row['question']}", flush=True)

        if row["answerable"]:
            answerable_total += 1
            hit = row["expected_page"] in found_pages
            if hit:
                retrieval_hits += 1

            record = {
                "id": row["id"],
                "type": "answerable",
                "expected_page": row["expected_page"],
                "retrieved_pages": found_pages,
                "retrieval_hit": hit,
            }

            if not retrieval_only:
                ans_text, cited, _ = call_with_retry(
                    lambda: answer_with_citations(
                        row["question"],
                        chunks,
                        vectors,
                        k=k,
                        hybrid=hybrid,
                        min_score=min_score,
                    )
                )
                cited_pages = [c["page"] for c in cited]
                kw_ok = all(
                    kw.lower() in ans_text.lower() for kw in row["expected_keywords"]
                )
                page_cited = row["expected_page"] in cited_pages
                ans_ok = kw_ok and page_cited
                if ans_ok:
                    answer_hits += 1
                record.update(
                    {
                        "answer": ans_text,
                        "cited_pages": cited_pages,
                        "keywords_ok": kw_ok,
                        "page_cited": page_cited,
                        "answer_ok": ans_ok,
                    }
                )
                if delay > 0:
                    time.sleep(delay)
        else:
            unanswerable_total += 1
            record = {
                "id": row["id"],
                "type": "unanswerable",
                "retrieved_pages": found_pages,
            }
            if not retrieval_only:
                ans_text, cited, _ = call_with_retry(
                    lambda: answer_with_citations(
                        row["question"],
                        chunks,
                        vectors,
                        k=k,
                        hybrid=hybrid,
                        min_score=min_score,
                    )
                )
                refused_ok = (
                    REFUSAL_TEXT.lower() in ans_text.lower() and len(cited) == 0
                )
                if refused_ok:
                    refusal_hits += 1
                record.update(
                    {
                        "answer": ans_text,
                        "cited_pages": [c["page"] for c in cited],
                        "refusal_ok": refused_ok,
                    }
                )
                if delay > 0:
                    time.sleep(delay)

        details.append(record)

    summary = {
        "pdf": str(pdf_path),
        "questions": str(questions_path),
        "index_id": index_id,
        "from_cache": from_cache,
        "chunk_count": len(chunks),
        "ocr_pages": ocr_pages,
        "size": size,
        "overlap": overlap,
        "k": k,
        "hybrid": hybrid,
        "min_score": min_score,
        "retrieval_only": retrieval_only,
        "retrieval_hit_rate": f"{retrieval_hits}/{answerable_total}",
        "retrieval_pct": round(100 * retrieval_hits / answerable_total, 1)
        if answerable_total
        else 0.0,
    }
    if not retrieval_only:
        summary.update(
            {
                "answer_accuracy": f"{answer_hits}/{answerable_total}",
                "answer_pct": round(100 * answer_hits / answerable_total, 1)
                if answerable_total
                else 0.0,
                "refusal_accuracy": f"{refusal_hits}/{unanswerable_total}",
                "refusal_pct": round(100 * refusal_hits / unanswerable_total, 1)
                if unanswerable_total
                else 0.0,
            }
        )
    return summary, details


def main():
    parser = argparse.ArgumentParser(description="Evaluate DocuQuery retrieval and answers.")
    parser.add_argument("--pdf", default="samples/campus_handbook.pdf")
    parser.add_argument("--questions", default="tests/questions.csv")
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--min-score", type=float, default=0.20)
    parser.add_argument("--dense-only", action="store_true")
    parser.add_argument("--delay", type=float, default=4.5)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    summary, details = evaluate(
        pdf_path=args.pdf,
        questions_path=args.questions,
        size=args.size,
        overlap=args.overlap,
        k=args.k,
        hybrid=not args.dense_only,
        min_score=args.min_score,
        retrieval_only=args.retrieval_only,
        delay=args.delay,
    )

    print("=== Evaluation Summary ===")
    print(f"PDF: {summary['pdf']} ({summary['chunk_count']} chunks, cache={summary['from_cache']})")
    print(f"Settings: size={summary['size']}, overlap={summary['overlap']}, k={summary['k']}")
    print(
        f"Retrieval hit rate: {summary['retrieval_hit_rate']} ({summary['retrieval_pct']}%)"
    )
    if not args.retrieval_only:
        print(
            f"Answer accuracy:    {summary['answer_accuracy']} ({summary['answer_pct']}%)"
        )
        print(
            f"Refusal accuracy:   {summary['refusal_accuracy']} ({summary['refusal_pct']}%)"
        )

    failures = []
    for d in details:
        if d["type"] == "answerable":
            ok = d["retrieval_hit"] and (args.retrieval_only or d.get("answer_ok", False))
        else:
            ok = args.retrieval_only or d.get("refusal_ok", False)
        if not ok:
            failures.append(d)

    if failures:
        print("\n=== Failures ===")
        for f in failures:
            print(f)
    else:
        print("\nAll questions passed!")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": summary, "details": details}, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
