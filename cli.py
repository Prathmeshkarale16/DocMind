"""Interactive terminal interface for the final grounded RAG pipeline."""

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from sentence_transformers import CrossEncoder

from phase4_grounding.citations import build_context_with_citations, print_citation_sources


def main():
    load_dotenv()

    dense_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"local_files_only": True},
    )
    sparse_embedding = FastEmbedSparse(model_name="Qdrant/bm25")
    store = QdrantVectorStore.from_existing_collection(
        embedding=dense_embeddings,
        sparse_embedding=sparse_embedding,
        path="data/qdrant_hybrid_db",
        collection_name="research_papers_hybrid",
        retrieval_mode=RetrievalMode.HYBRID,
    )
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    prompt = PromptTemplate.from_template("""
You are a research-paper assistant. Answer only using the provided context.
If the answer is not contained in the context, reply exactly:
"I don't have enough information in the provided papers."
Add citations such as [1] or [2] after every factual claim.

Question: {question}
Context: {context}
""")

    print("Research RAG CLI. Type 'exit' to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        candidates = store.similarity_search(question, k=20)
        scores = reranker.predict([[question, doc.page_content] for doc in candidates])
        reranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)[:5]
        context, citation_map = build_context_with_citations(reranked)
        answer = (prompt | llm).invoke({"question": question, "context": context})

        print("\nAnswer:\n" + answer.content)
        print_citation_sources(citation_map)


if __name__ == "__main__":
    main()
