import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from sentence_transformers import CrossEncoder

from phase4_grounding.citations import build_context_with_citations

load_dotenv()

with Path("evaluation/questions.json").open("r", encoding="utf-8") as file:
    questions = json.load(file)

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

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

prompt = PromptTemplate.from_template("""
You are a research-paper assistant.

Answer only using the provided context.
If the answer is not contained in the context, reply exactly:
"I don't have enough information in the provided papers."

Add citations such as [1] or [2] after every factual claim.
Do not use knowledge outside the context.

Question:
{question}

Context:
{context}
""")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
)

results_output = []
correct_abstentions = 0
unanswerable_count = 0

for item in questions:
    question = item["question"]

    hybrid_results = hybrid_store.similarity_search(query=question, k=20)

    query_chunk_pairs = []

    for document in hybrid_results:
        query_chunk_pairs.append([question, document.page_content])

    scores = reranker.predict(query_chunk_pairs)

    reranked_results = list(zip(hybrid_results, scores))
    reranked_results.sort(key=lambda item: item[1], reverse=True)

    top_5_results = reranked_results[:5]

    context, citation_map = build_context_with_citations(top_5_results)

    response = (prompt | llm).invoke({
        "question": question,
        "context": context,
    })

    answer = response.content.strip()
    abstained = answer == "I don't have enough information in the provided papers."

    if not item["answerable"]:
        unanswerable_count += 1

        if abstained:
            correct_abstentions += 1

    results_output.append({
        "id": item["id"],
        "question": question,
        "answerable": item["answerable"],
        "answer": answer,
        "abstained": abstained,
        "citation_map": citation_map,
    })

    print(f"{item['id']} | Abstained: {abstained}")
    print(f"Question: {question}")
    print(f"Answer: {answer}\n")

output_folder = Path("evaluation/results")
output_folder.mkdir(exist_ok=True)

output_path = output_folder / "phase4_grounding_results.json"

with output_path.open("w", encoding="utf-8") as file:
    json.dump(results_output, file, indent=2, ensure_ascii=False)

print("=" * 60)
print("Phase 4 grounding evaluation")
print(f"Unanswerable questions: {unanswerable_count}")
print(f"Correct abstentions: {correct_abstentions}")
print(f"Abstention accuracy: {correct_abstentions / unanswerable_count:.2%}")
print(f"Saved answers: {output_path}")
