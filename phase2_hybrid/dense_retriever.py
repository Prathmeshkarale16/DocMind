from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

vector_store = QdrantVectorStore.from_existing_collection(
    embedding= embeddings,
    path = "data/qdrant_db",
    collection_name = "research_papers"
)

query = "What is Dense Passage Retrieval?"

result = vector_store.similarity_search_with_score(
    query=query,
    k=5
)

print(f"\nQuestion: {query}\n")

for rank, (document, score) in enumerate(result, start=1):
    print(f"--- Dense Result {rank} | Score: {score:.4f} ---")
    print(f"Source: {document.metadata.get('source')}")
    print(f"Page: {document.metadata.get('page')}")
    print(document.page_content[:500])
    print()
