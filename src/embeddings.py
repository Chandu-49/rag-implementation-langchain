import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    load_dotenv()

    if not os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        raise ValueError(
            "Google API key not found. Add GOOGLE_API_KEY to your .env file."
        )

    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )


def embed_documents(
    chunks: list[Document],
    embedding_model: GoogleGenerativeAIEmbeddings
) -> list[list[float]]:

    texts = [chunk.page_content for chunk in chunks]

    return embedding_model.embed_documents(texts)


def embed_query(
    query: str,
    embedding_model: GoogleGenerativeAIEmbeddings
) -> list[float]:

    return embedding_model.embed_query(query)