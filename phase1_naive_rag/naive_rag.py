from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from phase4_grounding.config import GROQ_MODEL_NAME

load_dotenv()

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

embeddings = HuggingFaceEmbeddings(
    model = "sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = QdrantVectorStore.from_documents(
    documents = chunks,
    embedding= embeddings,
    path = "data/qdrant_db",
    collection_name = "research_papers"
)

query = "What is Dense Passage Retrieval?"

results = vector_store.similarity_search_with_score(
    query=query,
    k=5,
)

print(f"\nQuestion: {query}\n")

for rank, (document, score) in enumerate(results, start=1):
    print(f"--- Result {rank} | Score: {score:.4f} ---")
    print(f"Source: {document.metadata.get('source')}")
    print(f"Page: {document.metadata.get('page')}")
    print(document.page_content[:500])
    print()
    
context_parts = []
for rank,(document,score) in enumerate(results,start=1):
    chunk_text = f"[{rank}] {document.page_content}"
    context_parts.append(chunk_text)
    
context = "\n\n".join(context_parts)

prompt = PromptTemplate.from_template(
   """You are a research-paper assistant.

    Answer the question using only the context below.
    If the answer is not in the context, reply exactly:
    "I don't have enough information in the provided papers."

    Add a citation such as [1] or [2] after every factual claim.

    Question:
    {question}

    Context:
    {context}
    """
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

chain = prompt | llm

response = chain.invoke({
    "question" : query,
    "context" : context
})

print("\nGrounded answer")
print(response.content)
print("\nCitation sources:")
for rank, (document, score) in enumerate(results, start=1):
    source = document.metadata.get("source")
    page = document.metadata.get("page")

    print(f"[{rank}] {source} | PDF page: {page}")
