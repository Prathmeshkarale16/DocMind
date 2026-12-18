"""Run one sample question through the shared grounded RAG pipeline."""

from dotenv import load_dotenv

load_dotenv()

from pipeline import answer_question, create_rag_components
from citations import print_citation_sources

question = "What two types of memory does the RAG model combine?"
result = answer_question(question, create_rag_components())

print("\nGrounded answer:")
print(result["answer"])
print_citation_sources(result["sources"])
