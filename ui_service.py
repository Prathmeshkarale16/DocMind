"""Streamlit-facing document ingestion adapter for DocMind's shared RAG pipeline."""

from pathlib import Path

from phase4_grounding.pipeline import (
    answer_question,
    create_rag_components,
    get_cached_store,
    get_store,
    pipeline_lock,
    set_cached_store,
)
from phase4_grounding.config import (
    COLLECTION_NAME,
    QDRANT_PATH,
    load_dense_embeddings,
    load_sparse_embeddings,
)

PAPERS_DIR = Path("data/papers")


def ingest_papers():
    """Index new PDFs into the existing hybrid collection without replacing it."""
    from dotenv import load_dotenv
    from langchain_community.document_loaders import PyPDFDirectoryLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_qdrant import QdrantVectorStore, RetrievalMode
    from qdrant_client import QdrantClient

    load_dotenv()
    pdfs = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        raise ValueError("Add at least one PDF before processing documents.")

    with pipeline_lock():
        already_indexed = set()
        store = get_cached_store()
        client = store.client if store is not None else None
        owns_client = False
        collection_exists = store is not None

        if client is None and Path(QDRANT_PATH).exists():
            client = QdrantClient(path=QDRANT_PATH)
            owns_client = True
        try:
            if client is not None:
                collection_exists = client.collection_exists(COLLECTION_NAME)
                if collection_exists:
                    offset = None
                    while True:
                        points, offset = client.scroll(
                            collection_name=COLLECTION_NAME,
                            limit=256,
                            offset=offset,
                            with_payload=True,
                            with_vectors=False,
                        )
                        for point in points:
                            metadata = (point.payload or {}).get("metadata", {})
                            source = metadata.get("source")
                            if source:
                                already_indexed.add(str(Path(source).resolve()))
                        if offset is None:
                            break
        finally:
            if owns_client:
                client.close()

        new_pdfs = [path for path in pdfs if str(path.resolve()) not in already_indexed]
        if not new_pdfs:
            return 0

        documents = []
        for pdf_path in new_pdfs:
            documents.extend(
                PyPDFDirectoryLoader(str(pdf_path.parent), glob=pdf_path.name).load()
            )
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        ).split_documents(documents)
        if not chunks:
            raise ValueError("No readable text was found in the uploaded PDFs.")

        if collection_exists:
            store = store or get_store()
            store.add_documents(chunks)
        else:
            store = QdrantVectorStore.from_documents(
                documents=chunks,
                embedding=load_dense_embeddings(),
                sparse_embedding=load_sparse_embeddings(),
                path=QDRANT_PATH,
                collection_name=COLLECTION_NAME,
                retrieval_mode=RetrievalMode.HYBRID,
            )
            set_cached_store(store)
        return len(new_pdfs)
