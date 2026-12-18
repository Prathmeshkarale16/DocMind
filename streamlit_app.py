from pathlib import Path
import os

import streamlit as st
from dotenv import load_dotenv

from phase4_grounding.config import GROQ_MODEL_NAME
from ui_service import answer_question, create_rag_components, ingest_papers


st.set_page_config(page_title="DocMind", page_icon="📚", layout="centered")

PAPERS_DIR = Path("data/papers")
PAPERS_DIR.mkdir(parents=True, exist_ok=True)
load_dotenv()
if "messages" not in st.session_state:
    st.session_state.messages = []


def friendly_error(exc, action):
    if "model_not_found" in str(exc) or "does not exist or you do not have access" in str(exc):
        return (
            f"The configured Groq model ({GROQ_MODEL_NAME}) is unavailable to this API key. "
            "Check model access or update the shared model configuration."
        )
    if "already accessed by another instance" in str(exc):
        return (
            "The local research index is already open in another DocMind server. "
            "Stop the other Streamlit process, then restart this app."
        )
    return f"DocMind couldn't {action}. Check your local index, model files, and API configuration, then try again."


def pretty_source(source):
    return Path(str(source)).name if source else "Source filename unavailable"


def show_sources(result):
    with st.expander("Sources", expanded=True):
        for rank, source in result["sources"].items():
            page = source.get("page")
            page_label = f" · PDF page {page + 1}" if isinstance(page, int) else ""
            passage = result["passages"].get(rank, "")
            st.markdown(f"**[{rank}] {pretty_source(source.get('source'))}{page_label}**")
            if passage:
                st.caption(passage)


def show_retrieval(result):
    with st.expander("Retrieval Details"):
        st.caption("Hybrid candidates returned by Qdrant (dense + sparse). The current backend does not expose separate dense, BM25, or RRF scores.")
        st.markdown("**Hybrid candidates**")
        for index, doc in enumerate(result["hybrid_candidates"], start=1):
            metadata = doc.metadata
            page = metadata.get("page")
            suffix = f" · page {page + 1}" if isinstance(page, int) else ""
            excerpt = doc.page_content[:240]
            st.markdown(f"{index}. **{pretty_source(metadata.get('source'))}**{suffix} — {excerpt}{'…' if len(doc.page_content) > 240 else ''}")
        st.markdown("**CrossEncoder reranked results**")
        for index, (doc, score) in enumerate(result["reranked"], start=1):
            st.markdown(f"{index}. {pretty_source(doc.metadata.get('source'))} · score `{float(score):.4f}`")
        st.markdown("**Final context sent to the LLM**")
        st.code(result["context"], language=None)


with st.sidebar:
    st.title("📚 DocMind")
    st.caption("Ask questions about your research papers.")
    st.divider()
    st.markdown("**Your papers**")
    uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if uploads:
        added, existed = [], []
        for upload in uploads:
            destination = PAPERS_DIR / Path(upload.name).name
            if destination.exists():
                existed.append(destination.name)
            else:
                destination.write_bytes(upload.getvalue())
                added.append(destination.name)
        if added:
            st.success(f"Added {len(added)} PDF{'s' if len(added) != 1 else ''}.")
        if existed:
            st.info("Already in the library: " + ", ".join(existed))

    papers = sorted(PAPERS_DIR.glob("*.pdf"))
    if papers:
        with st.expander(f"{len(papers)} paper{'s' if len(papers) != 1 else ''} in library"):
            for paper in papers:
                st.caption(f"📄 {paper.name}")
    else:
        st.info("Your library is empty. Upload a PDF to get started.")

    if st.button("Process documents", type="primary", disabled=not papers, use_container_width=True):
        with st.spinner("Reading papers and updating the hybrid index…"):
            try:
                count = ingest_papers()
                st.success("All available PDFs are indexed." if count == 0 else f"Processed {count} new PDF{'s' if count != 1 else ''}.")
            except Exception as exc:
                st.error(friendly_error(exc, "process the documents"))

if not st.session_state.messages:
    st.markdown("## What would you like to know?")
    st.caption("Ask a question about your papers. DocMind will answer with sources.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("result"):
            show_sources(message["result"])
            show_retrieval(message["result"])

question = st.chat_input("Ask something about your papers…", disabled=not papers)
if question is not None:
    question = question.strip()
    if not question:
        st.warning("Please enter a question.")
    elif not papers:
        st.warning("Upload a PDF before asking a question.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                if not Path("data/qdrant_hybrid_db").exists():
                    raise RuntimeError("No processed document index was found. Select Process documents in the sidebar first.")
                if not os.getenv("GROQ_API_KEY"):
                    raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file and restart the app.")
                with st.spinner("Connecting to the research index…"):
                    components = create_rag_components()
                with st.spinner("Searching papers and drafting an answer…"):
                    result = answer_question(question, components)
                result["passages"] = {
                    rank: doc.page_content
                    for rank, (doc, _) in enumerate(result["reranked"], start=1)
                }
                st.markdown(result["answer"])
                show_sources(result)
                show_retrieval(result)
                st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})
            except Exception as exc:
                message = friendly_error(exc, "answer that question")
                st.error(message)
                st.session_state.messages.append({"role": "assistant", "content": message})
