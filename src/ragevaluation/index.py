from ragevaluation.filereader import extract_paragraph
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import  InMemoryVectorStore



embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore =  InMemoryVectorStore(embedding=embeddings)
vectorstore.add_documents(extract_paragraph("pdfs/Penguins_ACL.pdf"))