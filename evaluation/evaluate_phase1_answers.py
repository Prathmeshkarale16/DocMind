"""Generate Phase 1 vector-only answers for a fair hallucination comparison."""

import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore


def main():
    load_dotenv()
    questions = json.loads(Path("evaluation/questions.json").read_text(encoding="utf-8"))
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"local_files_only": True},
    )
    store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        path="data/qdrant_db",
        collection_name="research_papers",
    )
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    prompt = PromptTemplate.from_template("""
You are a research-paper assistant. Answer only using the provided context.
If the answer is not contained in the context, reply exactly:
"I don't have enough information in the provided papers."
Add citations such as [1] or [2] after every factual claim.

Question: {question}
Context: {context}
""")

    outputs = []
    for item in questions:
        documents = store.similarity_search(item["question"], k=5)
        context = "\n\n".join(f"[{rank}] {doc.page_content}" for rank, doc in enumerate(documents, 1))
        answer = (prompt | llm).invoke({"question": item["question"], "context": context}).content.strip()
        outputs.append({
            "id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "answer": answer,
            "abstained": answer == "I don't have enough information in the provided papers.",
            "citation_map": {
                rank: {"source": doc.metadata.get("source"), "page": doc.metadata.get("page")}
                for rank, doc in enumerate(documents, 1)
            },
        })

    output_path = Path("evaluation/results/phase1_answer_results.json")
    output_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(outputs)} Phase 1 answers to {output_path}")
    print("Label this file with the same grounding rubric as Phase 4 before comparing hallucination rates.")


if __name__ == "__main__":
    main()
