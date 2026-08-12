from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from sentence_transformers import CrossEncoder

from citations import build_context_with_citations, print_citation_sources

load_dotenv()

question = "What two types of memory does the RAG model combine?"

dense_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"local_files_only": True},
)

sparse_embedding = FastEmbedSparse(model_name="Qdrant/bm25")

hybrid_store = QdrantVectorStore.from_existing_collection(
    embedding=dense_embeddings,
    sparse_embedding=sparse_embedding,
    path="data/qdrant_hybrid_db",
    collection_name="research_papers_hybrid",
    retrieval_mode=RetrievalMode.HYBRID,
)

hybrid_results = hybrid_store.similarity_search(
    query=question,
    k=20,
)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

query_chunk_pairs = []

for document in hybrid_results:
    query_chunk_pairs.append([question, document.page_content])

scores = reranker.predict(query_chunk_pairs)

reranked_results = list(zip(hybrid_results, scores))
reranked_results.sort(key=lambda item: item[1], reverse=True)

top_5_results = reranked_results[:5]

context, citation_map = build_context_with_citations(top_5_results)

prompt = PromptTemplate.from_template("""
You are a research-paper assistant.

Answer only using the provided context.
If the answer is not contained in the context, reply exactly:
"I don't have enough information in the provided papers."

Add citations such as [1] or [2] after every factual claim.
Do not cite a source unless it supports the claim.

Question:
{question}

Context:
{context}
""")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
)

response = (prompt | llm).invoke({
    "question": question,
    "context": context,
})

print("\nGrounded answer:")
print(response.content)

print_citation_sources(citation_map)
