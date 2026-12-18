"""Interactive terminal interface for the final grounded RAG pipeline."""

from dotenv import load_dotenv

from phase4_grounding.citations import print_citation_sources
from phase4_grounding.pipeline import answer_question, create_rag_components


def main():
    load_dotenv()
    components = create_rag_components()
    print("Research RAG CLI. Type 'exit' to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        result = answer_question(question, components)
        print("\nAnswer:\n" + result["answer"])
        print_citation_sources(result["sources"])


if __name__ == "__main__":
    main()
