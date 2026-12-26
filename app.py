import sys
import streamlit as st

sys.path.append("src")
from ingest import build_index
from answer import answer

st.set_page_config(page_title="Ask Your Documents")
st.title("Ask Your Documents")
files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if files:
    key = [(f.name, f.size) for f in files]
    if st.session_state.get("key") != key:
        with st.spinner("Reading documents..."):
            st.session_state.index = build_index(files)
            st.session_state.key = key

    question = st.chat_input("Ask a question")
    if question:
        st.chat_message("user").write(question)
        try:
            text, sources = answer(question, *st.session_state.index)
            st.chat_message("assistant").write(text)
            with st.expander("Text used"):
                for c in sources:
                    st.caption(f"{c['file']}, page {c['page']}")
                    st.write(c["text"])
        except Exception as e:
            st.error(f"Could not get an answer: {e}")
