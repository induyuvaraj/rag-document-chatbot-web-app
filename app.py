import streamlit as st

import rag

st.set_page_config(page_title="Chat with your documents")
st.title("Chat with your documents")

with st.sidebar:
    api_key = st.text_input("Gemini API key", type="password")
    files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"],
                             accept_multiple_files=True)
    process = st.button("Process documents")

if process:
    if not api_key or not files:
        st.sidebar.error("Add your API key and at least one file.")
    else:
        try:
            with st.spinner("Reading and indexing..."):
                st.session_state.index = rag.build_index(rag.make_client(api_key), files)
            st.session_state.history = []
            st.sidebar.success(f"Indexed {st.session_state.index.count()} chunks.")
        except Exception as e:
            st.sidebar.error(f"Could not index: {e}")

for role, text in st.session_state.get("history", []):
    st.chat_message(role).write(text)

question = st.chat_input("Ask a question about your documents")
if question:
    if "index" not in st.session_state or not api_key:
        st.warning("Add your API key and process your documents first.")
    else:
        st.chat_message("user").write(question)
        try:
            with st.spinner("Searching..."):
                text, sources = rag.answer(rag.make_client(api_key),
                                           st.session_state.index, question)
            with st.chat_message("assistant"):
                st.write(text)
                with st.expander("Retrieved passages"):
                    for doc, meta in sources:
                        st.caption(f"{meta['source']}, page {meta['page']}")
                        st.text(doc)
            st.session_state.history += [("user", question), ("assistant", text)]
        except Exception as e:
            st.error(f"Could not answer: {e}")
