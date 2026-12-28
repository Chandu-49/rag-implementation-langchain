
from langchain_core.documents import Document
from langchain_chroma import Chroma


def retrieve_documents(
    vector_store: Chroma,
    query: str,
    k: int = 3
) -> list[Document]:

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    relevant_documents = vector_store.similarity_search(
        query=query,
        k=k
    )

    return relevant_documents
