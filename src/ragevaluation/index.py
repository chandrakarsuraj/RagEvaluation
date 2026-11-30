from functools import lru_cache
from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from src.ragevaluation.filereader import extract_paragraph

PDF_PATH = Path(__file__).resolve().parents[2] / "pdfs" / "Penguins_ACL.pdf"


@lru_cache(maxsize=1)
def get_vectorstore() -> InMemoryVectorStore:
    """Load and embed the PDF on first search, not while importing the app."""
    print(f"Indexing PDF for retrieval: {PDF_PATH}", flush=True)
    documents = extract_paragraph(PDF_PATH)
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        request_timeout=30,
        max_retries=0,
    )
    vectorstore = InMemoryVectorStore(embedding=embeddings)
    vectorstore.add_documents(documents)
    print(f"Indexed {len(documents)} PDF chunks.", flush=True)
    return vectorstore
