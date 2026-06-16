"""
app.py – Streamlit front-end for the PDF RAG system
"""

import os
import shutil
import logging
import time
from pathlib import Path

import streamlit as st

import config
import llm as llm_client
import ingest as ingest_mod
import retriever as ret_mod
import prompt as prompt_mod

logging.basicConfig(level=logging.INFO)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# Session state defaults
# ─────────────────────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "active_pdf_id" not in st.session_state:
    st.session_state.active_pdf_id = None
if "active_filename" not in st.session_state:
    st.session_state.active_filename = None


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 PDF RAG")
    st.caption("Powered by ChromaDB + Ollama")

    # ── Ollama status ─────────────────────────────────────────────────────────
    ollama_ok = llm_client.is_ollama_running()
    if ollama_ok:
        st.success(f"Ollama ✅  ({config.OLLAMA_MODEL})")
        available_models = llm_client.list_local_models()
        if available_models:
            chosen_model = st.selectbox(
                "Model",
                available_models,
                index=available_models.index(config.OLLAMA_MODEL)
                      if config.OLLAMA_MODEL in available_models
                      else 0,
            )
            config.OLLAMA_MODEL = chosen_model
    else:
        st.error(f"Ollama ❌  not reachable at {config.OLLAMA_BASE_URL}")

    st.divider()

    # ── PDF upload ────────────────────────────────────────────────────────────
    st.subheader("📄 Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF (any size)",
        type=["pdf"],
        help="Large PDFs are automatically sharded across multiple ChromaDB collections.",
    )

    if uploaded_file:
        save_path = os.path.join(config.UPLOAD_DIR, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.status(f"Ingesting **{uploaded_file.name}**…", expanded=True) as status:
            progress_bar = st.progress(0, text="Extracting pages…")

            def on_progress(page_num, total_pages, total_chunks):
                if total_pages:
                    pct = min(int(page_num / total_pages * 90), 90)
                    progress_bar.progress(
                        pct,
                        text=f"Page {page_num}/{total_pages} • {total_chunks} chunks so far",
                    )

            try:
                result = ingest_mod.ingest_pdf(save_path, progress_callback=on_progress)
                progress_bar.progress(100, text="Done!")
                if result["already_existed"]:
                    status.update(label="✅ Already indexed – loading from cache", state="complete")
                else:
                    status.update(
                        label=(
                            f"✅ Indexed **{result['filename']}**  "
                            f"({result['total_pages']} pages • "
                            f"{result['total_chunks']:,} chunks • "
                            f"{result['num_shards']} shard(s))"
                        ),
                        state="complete",
                    )

                st.session_state.active_pdf_id   = result["pdf_id"]
                st.session_state.active_filename  = result["filename"]
                st.session_state.chat_history     = []

            except Exception as exc:
                status.update(label=f"❌ Error: {exc}", state="error")

    st.divider()

    # ── Indexed PDFs ──────────────────────────────────────────────────────────
    st.subheader("🗂 Indexed PDFs")
    ingested = ingest_mod.list_ingested_pdfs()

    if not ingested:
        st.caption("No PDFs indexed yet.")
    else:
        search_all = st.checkbox("Search ALL PDFs", value=False)
        if search_all:
            st.session_state.active_pdf_id  = None
            st.session_state.active_filename = "All PDFs"

        for info in ingested:
            col1, col2 = st.columns([4, 1])
            label = (
                f"**{info['filename']}**\n"
                f"_{info.get('total_pages',0)} pages • "
                f"{info.get('total_chunks',0):,} chunks • "
                f"{info.get('num_shards',1)} shard(s)_"
            )
            with col1:
                if st.button(label, key=f"sel_{info['pdf_id']}", use_container_width=True):
                    st.session_state.active_pdf_id   = info["pdf_id"]
                    st.session_state.active_filename  = info["filename"]
                    st.session_state.chat_history     = []
                    st.rerun()
            with col2:
                if st.button("🗑", key=f"del_{info['pdf_id']}", help="Delete"):
                    ingest_mod.delete_pdf(info["pdf_id"])
                    if st.session_state.active_pdf_id == info["pdf_id"]:
                        st.session_state.active_pdf_id  = None
                        st.session_state.active_filename = None
                    st.rerun()

    st.divider()
    st.caption(f"Embedding: `{config.EMBEDDING_BACKEND}/{config.EMBEDDING_MODEL}`")
    st.caption(f"Chunk size: {config.CHUNK_SIZE} • Overlap: {config.CHUNK_OVERLAP}")
    st.caption(f"Max docs/collection: {config.MAX_DOCS_PER_COLLECTION:,}")


# ─────────────────────────────────────────────────────────────────────────────
# Main chat area
# ─────────────────────────────────────────────────────────────────────────────
active_fn = st.session_state.get("active_filename")
if active_fn:
    st.title(f"💬 Chat with: {active_fn}")
else:
    st.title("💬 PDF RAG Assistant")
    st.info("Upload a PDF or select one from the sidebar to begin.")

# Render chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Input ─────────────────────────────────────────────────────────────────────
user_input = st.chat_input(
    "Ask a question about your PDF…",
    disabled=(not st.session_state.get("active_pdf_id") and not active_fn),
)

if user_input:
    if not ollama_ok:
        st.error("Ollama is not running. Please start it first.")
        st.stop()

    # Show user message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    # ── Optional: condense follow-up into standalone question ─────────────────
    history = st.session_state.chat_history[:-1]  # exclude current message
    query   = user_input
    if len(history) >= 2:
        try:
            condense_prompt = prompt_mod.build_condense_prompt(history, user_input)
            query = llm_client.chat(
                condense_prompt,
                system=prompt_mod.CONDENSE_SYSTEM,
                temperature=0.0,
            ).strip()
        except Exception:
            query = user_input  # fallback

    # ── Retrieve context ──────────────────────────────────────────────────────
    with st.spinner("Searching document(s)…"):
        hits    = ret_mod.retrieve(query, pdf_id=st.session_state.active_pdf_id)
        context = ret_mod.format_context(hits)

    # ── Generate answer (streaming) ───────────────────────────────────────────
    rag_prompt = prompt_mod.build_rag_prompt(user_input, context)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        answer = ""
        try:
            for token in llm_client.chat(
                rag_prompt,
                system=prompt_mod.RAG_SYSTEM,
                stream=True,
                temperature=0.2,
            ):
                answer += token
                placeholder.markdown(answer + "▌")
            placeholder.markdown(answer)
        except RuntimeError as e:
            answer = f"❌ {e}"
            placeholder.error(answer)

        # Show sources in an expander
        if hits:
            with st.expander(f"📎 Sources ({len(hits)} chunks)", expanded=False):
                for i, hit in enumerate(hits, 1):
                    meta = hit["metadata"]
                    st.markdown(
                        f"**Chunk {i}** · {meta.get('filename','?')} · "
                        f"Page {meta.get('page','?')} · "
                        f"Distance `{hit['distance']:.4f}`"
                    )
                    st.text(hit["text"][:400] + ("…" if len(hit["text"]) > 400 else ""))
                    st.divider()

    st.session_state.chat_history.append({"role": "assistant", "content": answer})
