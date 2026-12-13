import html
import sys
from pathlib import Path

import numpy as np
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from documents import chunk_markdown, clean_markdown, extract_markdown
from rag import EMBEDDING_MODELS, NOT_FOUND, VectorStore, ask_qwen, embed_chunks, load_minilm

st.set_page_config(page_title="DocuMind", layout="centered")
st.html(f"<style>{APP_DIR.joinpath('styles.css').read_text()}</style>")


@st.cache_resource
def get_minilm():
    return load_minilm()


def init_state():
    defaults = {
        "stores": {},
        "file_cache": {},
        "file_sig": [],
        "messages": [],
        "empty_notice": False,
        "selected_model": next(iter(EMBEDDING_MODELS)),
        "prompt_input": "",
        "pending_question": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def embed_new_files(new_files, cache, minilm):
    bar = st.progress(0.0)
    ranges = {
        "EmbeddingGemma 2": (0.15, 0.80),
        "MiniLM-L6-v2": (0.80, 1.00),
    }
    share = 1 / len(new_files)
    for n, (key, file) in enumerate(new_files.items()):
        base = n * share
        markdown = clean_markdown(extract_markdown(file.getvalue(), file.name))
        chunks = chunk_markdown(markdown, file.name)
        bar.progress(base + share * 0.15)
        vectors = {}
        for label, model_name in EMBEDDING_MODELS.items():
            if not chunks:
                break
            s, e = (base + share * r for r in ranges[label])
            vectors[label] = embed_chunks(
                chunks, model_name, minilm, on_progress=lambda p, s=s, e=e: bar.progress(s + (e - s) * p)
            )
        cache[key] = {"chunks": chunks, "vectors": vectors}
    bar.empty()


def process_documents(files):
    cache = st.session_state.file_cache
    current = {(f.name, f.size): f for f in files}
    for key in list(cache):
        if key not in current:
            del cache[key]

    minilm = get_minilm()
    new_files = {key: f for key, f in current.items() if key not in cache}
    if new_files:
        embed_new_files(new_files, cache, minilm)

    entries = [cache[key] for key in current if cache[key]["chunks"]]
    all_chunks = [chunk for entry in entries for chunk in entry["chunks"]]
    stores = {}
    for label, model_name in EMBEDDING_MODELS.items():
        store = VectorStore(model_name, minilm=minilm)
        vectors = np.vstack([entry["vectors"][label] for entry in entries]) if entries else None
        store.load(all_chunks, vectors)
        stores[label] = store

    st.session_state.stores = stores
    st.session_state.empty_notice = len(all_chunks) == 0


def reset_workspace():
    st.session_state.stores = {}
    st.session_state.file_cache = {}
    st.session_state.file_sig = []
    st.session_state.empty_notice = False
    clear_chat()


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending_question = ""


def submit_question():
    text = st.session_state.prompt_input.strip()
    if text:
        st.session_state.pending_question = text
    st.session_state.prompt_input = ""


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            name = html.escape(src["filename"])
            section = html.escape(src["section"])
            body = html.escape(src["text"]).replace("\n", "<br>")
            st.html(
                f'<div class="source-card">'
                f'<div class="source-meta">[{i}] {name} &middot; {section} &middot; {src["score"]:.2f}</div>'
                f"<div>{body}</div>"
                f"</div>"
            )


def render_sidebar():
    with st.sidebar:
        st.html('<div class="section-label">Documents</div>')
        files = st.file_uploader(
            "Upload documents",
            type=["pdf", "docx", "txt", "pptx"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="uploader",
        )

        sig = [(f.name, f.size) for f in files] if files else []
        if sig != st.session_state.file_sig:
            if files:
                process_documents(files)
                st.session_state.file_sig = sig
            else:
                reset_workspace()
            st.rerun()

        if st.session_state.file_sig:
            st.button("Clear chat", type="secondary", width="stretch", on_click=clear_chat)


def render_search_bar():
    with st.bottom:
        with st.container(key="chat_bar"):
            with st.form("chat_form", border=True):
                st.text_input(
                    "Ask a question",
                    key="prompt_input",
                    placeholder="Ask a question",
                    label_visibility="collapsed",
                )
                col_model, _, col_send = st.columns(
                    [2.5, 3.7, 0.8],
                    vertical_alignment="center",
                    wrap=False,
                )
                with col_model:
                    st.selectbox(
                        "Embedding model",
                        list(EMBEDDING_MODELS.keys()),
                        key="selected_model",
                        label_visibility="collapsed",
                        persist_state="session",
                    )
                with col_send:
                    st.form_submit_button(
                        "↑",
                        type="primary",
                        width="stretch",
                        on_click=submit_question,
                    )


def render_chat():
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_sources(msg.get("sources", []))

    render_search_bar()

    question = st.session_state.pending_question
    if not question:
        return
    st.session_state.pending_question = ""
    st.session_state.messages.append({"role": "user", "content": question})

    with chat_container:
        with st.chat_message("user"):
            st.markdown(question)

        store = st.session_state.stores.get(st.session_state.selected_model)
        sources = store.search(question) if store else []
        with st.chat_message("assistant"):
            answer = st.write_stream(ask_qwen(question, sources)) or NOT_FOUND
            found = answer.strip().rstrip(".").lower() != NOT_FOUND.rstrip(".").lower()
            shown_sources = sources if found else []
            render_sources(shown_sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": shown_sources}
    )


init_state()
st.html('<div class="brand">DocuMind</div>')
render_sidebar()

active_store = st.session_state.stores.get(st.session_state.selected_model)
if st.session_state.empty_notice:
    st.html('<div class="notice">No readable text found in uploaded files.</div>')
elif not active_store or not active_store.chunks:
    st.html('<div class="notice">Upload PDF, DOCX, TXT, or PPTX files to begin.</div>')
else:
    render_chat()
