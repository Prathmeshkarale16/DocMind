from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    QdrantVectorStore,
    FastEmbedSparse,
    RetrievalMode
)

loader = PyPDFDirectoryLoader(
    path="data/papers",
    glob="*.pdf",
)

docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

chunks = text_splitter.split_documents(docs)

dense_embeddings = HuggingFaceEmbeddings(
    model = "sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"local_files_only": True}
)

sparse_embedding = FastEmbedSparse(
   model_name="Qdrant/bm25"
)

hybrid_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=dense_embeddings,
    sparse_embedding=sparse_embedding,
    path="data/qdrant_hybrid_db",
    collection_name="research_papers_hybrid",
    retrieval_mode=RetrievalMode.HYBRID,
)

query = "What is Dense Passage Retrieval?"

results = hybrid_store.similarity_search(
    query=query,
    k=20
)

print(f"\nQuestion: {query}\n")

for rank, document in enumerate(results, start=1):
    print(f"--- Hybrid Result {rank} ---")
    print(f"Source: {document.metadata.get('source')}")
    print(f"Page: {document.metadata.get('page')}")
    print(document.page_content[:500])
    print()
    
