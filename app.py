import sys
import uuid
import streamlit as st

sys.path.append("src")
from ingest import (
    MAX_FILE_SIZE_MB,
    MAX_PAGES_PER_FILE,
    MIN_WORDS_FOR_TEXT_PAGE,
    compute_index_id,
    delete_saved_index,
    get_index_metadata,
    list_saved_indexes,
    load_index,
    load_or_build_index,
)
from answer import answer_with_citations


def render_sources(cited: list[dict], searched: list[dict]) -> None:
    if cited:
        refs = ", ".join(
            f"[{c['number']}] {c['file']}, page {c['page']}" for c in cited
        )
        st.caption(f"Verified sources: {refs}")
    if searched:
        with st.expander(f"Passages searched ({len(cited)} of {len(searched)} cited)"):
            for c in searched:
                status = "Cited" if c.get("cited") else "Not cited"
                score_note = f", score {c['score']:.2f}" if "score" in c else ""
                st.caption(
                    f"[{c['number']}] {c['file']}, page {c['page']} — {status}{score_note}"
                )
                st.write(c["text"])


def clear_chat() -> None:
    st.session_state.messages = []


def activate_saved_index(index_id: str, file_names: list[str], ocr_pages: int = 0) -> None:
    loaded = load_index(index_id)
    if loaded is not None:
        meta = get_index_metadata(index_id)
        st.session_state.index = loaded
        st.session_state.active_key = index_id
        st.session_state.active_files = file_names
        st.session_state.ocr_pages = ocr_pages
        st.session_state.ocr_failed_pages = meta.get("ocr_failed_pages", [])
        st.session_state.index_source = "Loaded from saved index"
        st.session_state.messages = []


def remove_saved_index(index_id: str) -> None:
    delete_saved_index(index_id)
    if st.session_state.get("active_key") == index_id:
        for k in (
            "index",
            "active_key",
            "active_files",
            "index_source",
            "ocr_pages",
            "ocr_failed_pages",
        ):
            st.session_state.pop(k, None)
        st.session_state.messages = []
        st.session_state.skip_upload_id = index_id


st.set_page_config(page_title="Ask Your Documents")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Saved indexes")
    saved = list_saved_indexes()
    if not saved:
        st.caption("Upload PDFs to save an index locally for instant reuse.")
    else:
        for item in saved:
            label = ", ".join(item["files"]) if item["files"] else item["id"]
            is_active = st.session_state.get("active_key") == item["id"]
            ocr_count = item.get("ocr_pages", 0)
            ocr_mode = "OCR on" if item.get("use_ocr", True) else "OCR off"
            detail = (
                f"{item['chunk_count']} chunks · {ocr_count} OCR"
                if ocr_count
                else f"{item['chunk_count']} chunks · {ocr_mode}"
            )
            with st.container(border=True):
                st.markdown(f"**{label}**" if is_active else label)
                st.caption(detail)
                with st.container(horizontal=True):
                    st.button(
                        "Loaded" if is_active else "Load",
                        icon=":material/folder_open:",
                        key=f"load_{item['id']}",
                        disabled=is_active,
                        on_click=activate_saved_index,
                        args=(item["id"], item["files"], ocr_count),
                    )
                    st.button(
                        "",
                        icon=":material/delete:",
                        type="tertiary",
                        key=f"del_{item['id']}",
                        help="Delete saved index",
                        on_click=remove_saved_index,
                        args=(item["id"],),
                    )

with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Ask Your Documents")
    if st.session_state.messages:
        st.button(
            "Clear chat",
            icon=":material/delete_sweep:",
            type="tertiary",
            key="clear_chat",
            on_click=clear_chat,
        )

files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
use_ocr = st.checkbox(
    "Use Gemini OCR for scanned pages",
    value=True,
    help=(
        f"Runs Gemini Vision OCR on pages with fewer than {MIN_WORDS_FOR_TEXT_PAGE} "
        f"selectable words (limits: {MAX_FILE_SIZE_MB} MB, {MAX_PAGES_PER_FILE} pages per PDF)."
    ),
)

if files:
    upload_id = compute_index_id(files, use_ocr=use_ocr)
    if upload_id != st.session_state.get("skip_upload_id"):
        st.session_state.pop("skip_upload_id", None)
        if st.session_state.get("active_key") != upload_id:
            progress = st.progress(0.0, text="Preparing documents...")

            def on_progress(done: int, total: int, message: str) -> None:
                ratio = (done / total) if total else 1.0
                progress.progress(min(max(ratio, 0.0), 1.0), text=message)

            try:
                chunks, vectors, from_cache, index_id, ocr_pages = load_or_build_index(
                    files, use_ocr=use_ocr, progress_callback=on_progress
                )
                meta = get_index_metadata(index_id)
                st.session_state.index = (chunks, vectors)
                st.session_state.active_key = index_id
                st.session_state.active_files = [f.name for f in files]
                st.session_state.ocr_pages = ocr_pages
                st.session_state.ocr_failed_pages = meta.get("ocr_failed_pages", [])
                st.session_state.index_source = (
                    "Loaded from saved index"
                    if from_cache
                    else "Indexed and saved locally"
                )
                st.session_state.messages = []
                progress.empty()
                st.rerun()
            except Exception as e:
                progress.empty()
                st.error(f"Could not read PDFs: {e}")
else:
    st.session_state.pop("skip_upload_id", None)

if "index" in st.session_state:
    active_files = ", ".join(st.session_state.get("active_files", []))
    chunk_count = len(st.session_state.index[0])
    ocr_pages = st.session_state.get("ocr_pages", 0)
    source_note = st.session_state.get("index_source", "")
    ocr_note = f", {ocr_pages} OCR page{'s' if ocr_pages != 1 else ''}" if ocr_pages else ""
    st.caption(f"Active: {active_files} ({chunk_count} chunks{ocr_note}) — {source_note}")
    if failed := st.session_state.get("ocr_failed_pages"):
        pages_list = ", ".join(f"{p['file']} p.{p['page']}" for p in failed)
        st.warning(
            f"OCR could not read {len(failed)} page(s) ({pages_list}). "
            "The rest of the document was still indexed.",
            title="Some scanned pages failed OCR",
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("cited", []), msg.get("searched", []))

    if question := st.chat_input("Ask a question", submit_mode="disable"):
        prior_history = list(st.session_state.messages)
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    text, cited, searched = answer_with_citations(
                        question, *st.session_state.index, history=prior_history
                    )
                st.write(text)
                render_sources(cited, searched)
                st.session_state.messages.append(
                    {"id": uuid.uuid4().hex, "role": "user", "content": question}
                )
                st.session_state.messages.append(
                    {
                        "id": uuid.uuid4().hex,
                        "role": "assistant",
                        "content": text,
                        "cited": cited,
                        "searched": searched,
                    }
                )
                st.rerun()
            except Exception as e:
                st.error(f"Could not get an answer: {e}")
