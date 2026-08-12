from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    FastEmbedSparse,
    QdrantVectorStore,
    RetrievalMode,
)
from sentence_transformers import CrossEncoder

query = "What is Dense Passage Retrieval?"

dense_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"local_files_only": True},
)

sparse_embedding = FastEmbedSparse(
    model_name="Qdrant/bm25"
)

hybrid_store = QdrantVectorStore.from_existing_collection(
    embedding = dense_embeddings,
    sparse_embedding=sparse_embedding,
    path="data/qdrant_hybrid_db",
    collection_name="research_papers_hybrid",
    retrieval_mode=RetrievalMode.HYBRID,
)

hybrid_results = hybrid_store.similarity_search(
    query=query,
    k=20,
)
reranker = CrossEncoder(
     "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

query_chunk_pairs = []

for document in hybrid_results:
    query_chunk_pairs.append([query,document.page_content])
    
scores = reranker.predict(query_chunk_pairs)

ranked_results = list(zip(hybrid_results,scores))
ranked_results.sort(key=lambda item:item[1],reverse=True)
top_5_results = ranked_results[:5]


print(f"\nQuestion: {query}\n")

for rank, (document, score) in enumerate(top_5_results, start=1):
    print(f"--- Reranked Result {rank} | Score: {score:.4f} ---")
    print(f"Source: {document.metadata.get('source')}")
    print(f"Page: {document.metadata.get('page')}")
    print(document.page_content[:500])
    print()
