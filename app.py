import sys
import uuid
import streamlit as st

sys.path.append("src")
from ingest import (
    delete_saved_index,
    list_saved_indexes,
    load_index,
    load_or_build_index,
    compute_index_id,
)
from answer import answer


def clear_chat() -> None:
    st.session_state.messages = []


def activate_saved_index(index_id: str, file_names: list[str]) -> None:
    loaded = load_index(index_id)
    if loaded is not None:
        st.session_state.index = loaded
        st.session_state.active_key = index_id
        st.session_state.active_files = file_names
        st.session_state.index_source = "Loaded from saved index"
        st.session_state.messages = []


def remove_saved_index(index_id: str) -> None:
    delete_saved_index(index_id)
    if st.session_state.get("active_key") == index_id:
        for k in ("index", "active_key", "active_files", "index_source"):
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
            with st.container(border=True):
                st.markdown(f"**{label}**" if is_active else label)
                st.caption(f"{item['chunk_count']} chunks")
                with st.container(horizontal=True):
                    st.button(
                        "Loaded" if is_active else "Load",
                        icon=":material/folder_open:",
                        key=f"load_{item['id']}",
                        disabled=is_active,
                        on_click=activate_saved_index,
                        args=(item["id"], item["files"]),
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

if files:
    upload_id = compute_index_id(files)
    if upload_id != st.session_state.get("skip_upload_id"):
        st.session_state.pop("skip_upload_id", None)
        if st.session_state.get("active_key") != upload_id:
            with st.spinner("Loading or indexing documents..."):
                try:
                    chunks, vectors, from_cache, index_id = load_or_build_index(files)
                    st.session_state.index = (chunks, vectors)
                    st.session_state.active_key = index_id
                    st.session_state.active_files = [f.name for f in files]
                    st.session_state.index_source = (
                        "Loaded from saved index"
                        if from_cache
                        else "Indexed and saved locally"
                    )
                    st.session_state.messages = []
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not read PDFs: {e}")
else:
    st.session_state.pop("skip_upload_id", None)

if "index" in st.session_state:
    active_files = ", ".join(st.session_state.get("active_files", []))
    chunk_count = len(st.session_state.index[0])
    source_note = st.session_state.get("index_source", "")
    st.caption(f"Active: {active_files} ({chunk_count} chunks) — {source_note}")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if sources := msg.get("sources"):
                with st.expander("Text used"):
                    for c in sources:
                        st.caption(f"{c['file']}, page {c['page']}")
                        st.write(c["text"])

    if question := st.chat_input("Ask a question", submit_mode="disable"):
        prior_history = list(st.session_state.messages)
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    text, sources = answer(
                        question, *st.session_state.index, history=prior_history
                    )
                st.write(text)
                with st.expander("Text used"):
                    for c in sources:
                        st.caption(f"{c['file']}, page {c['page']}")
                        st.write(c["text"])
                st.session_state.messages.append(
                    {"id": uuid.uuid4().hex, "role": "user", "content": question}
                )
                st.session_state.messages.append(
                    {
                        "id": uuid.uuid4().hex,
                        "role": "assistant",
                        "content": text,
                        "sources": sources,
                    }
                )
                st.rerun()
            except Exception as e:
                st.error(f"Could not get an answer: {e}")
