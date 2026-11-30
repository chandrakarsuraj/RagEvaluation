from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader
from typing import List
from pathlib import Path
from rich import print
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

def extract_paragraph(pdf_path: str| Path)-> List[str]:
    """Takes pdf path and returns array of chuks"""
    loader = PyPDFLoader(Path(pdf_path))
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]  # paragraph → line → word → char
    )
    chunks = splitter.split_documents(documents)
    return chunks


