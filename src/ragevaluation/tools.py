from langchain.tools import tool

from src.ragevaluation.index import get_vectorstore

last_retrieved_context = []


@tool
def collecting_info(query: str) -> str:
    """Search the PDF knowledge base and return relevant information."""
    global last_retrieved_context

    print("Searching the PDF knowledge base...", flush=True)
    docs = get_vectorstore().similarity_search(query, k=2)

    # Save the chunks actually retrieved for this query.
    last_retrieved_context = [doc.page_content for doc in docs]
    return "\n\n".join(last_retrieved_context)
