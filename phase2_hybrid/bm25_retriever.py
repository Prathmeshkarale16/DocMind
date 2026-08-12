from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever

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

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

query = "What is Dense Passage Retrieval?"

result = bm25_retriever.invoke(query)

print(f"\nQuestion : {query}\n")

for rank,document in enumerate(result,start=1):
    print(f"--BM25 result {rank}--")
    print(f"Source : {document.metadata.get('source')}")
    print(f"Page : {document.metadata.get('page')}")
    print(document.page_content[:500])
    print()