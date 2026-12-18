"""Shared retrieval, reranking, citation, and generation pipeline."""

from threading import RLock

try:
    from .citations import build_context_with_citations
    from .config import (
        COLLECTION_NAME,
        GROQ_MODEL_NAME,
        QDRANT_PATH,
        load_dense_embeddings,
        load_reranker,
        load_sparse_embeddings,
    )
except ImportError:  # Supports running grounding.py directly from its folder.
    from citations import build_context_with_citations
    from config import (
        COLLECTION_NAME,
        GROQ_MODEL_NAME,
        QDRANT_PATH,
        load_dense_embeddings,
        load_reranker,
        load_sparse_embeddings,
    )

_STORE = None
_COMPONENTS = None
_PIPELINE_LOCK = RLock()


def pipeline_lock():
    return _PIPELINE_LOCK


def get_cached_store():
    return _STORE


def set_cached_store(store):
    global _STORE
    _STORE = store


def get_store():
    """Return the process-wide handle to DocMind's existing hybrid collection."""
    global _STORE
    from langchain_qdrant import QdrantVectorStore, RetrievalMode

    with _PIPELINE_LOCK:
        if _STORE is None:
            _STORE = QdrantVectorStore.from_existing_collection(
                embedding=load_dense_embeddings(),
                sparse_embedding=load_sparse_embeddings(),
                path=QDRANT_PATH,
                collection_name=COLLECTION_NAME,
                retrieval_mode=RetrievalMode.HYBRID,
            )
        return _STORE


def create_rag_components():
    """Create shared retrieval, reranking, and answer-generation components."""
    global _COMPONENTS
    from langchain_core.prompts import PromptTemplate
    from langchain_groq import ChatGroq

    with _PIPELINE_LOCK:
        if _COMPONENTS is not None:
            return _COMPONENTS
        store = get_store()
        reranker = load_reranker()
        llm = ChatGroq(model=GROQ_MODEL_NAME, temperature=0)
        prompt = PromptTemplate.from_template("""
You are a research-paper assistant. Answer only using the provided context.
If the answer is not contained in the context, reply exactly:
"I don't have enough information in the provided papers."
Add citations such as [1] or [2] after every factual claim.
Do not cite a source unless it supports the claim.

Question: {question}
Context: {context}
""")
        _COMPONENTS = (store, reranker, prompt | llm)
        return _COMPONENTS


def answer_question(question, components=None):
    """Run hybrid retrieval, reranking, citation construction, and generation."""
    if components is None:
        components = create_rag_components()
    store, reranker, chain = components
    with _PIPELINE_LOCK:
        candidates = store.similarity_search(question, k=20)
    scores = reranker.predict([[question, doc.page_content] for doc in candidates])
    reranked = sorted(
        zip(candidates, scores), key=lambda item: item[1], reverse=True
    )[:5]
    context, citation_map = build_context_with_citations(reranked)
    answer = chain.invoke({"question": question, "context": context})
    return {
        "answer": answer.content,
        "sources": citation_map,
        "hybrid_candidates": candidates,
        "reranked": reranked,
        "context": context,
    }
