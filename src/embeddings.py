
import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings


class GeminiEmbeddings(Embeddings):
    """Generate retrieval-optimized document and query embeddings."""

    def __init__(self):
        load_dotenv()

        if not (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        ):
            raise ValueError(
                "Google API key not found. "
                "Add GOOGLE_API_KEY to your .env file."
            )

        self.document_model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            task_type="RETRIEVAL_DOCUMENT"
        )

        self.query_model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            task_type="RETRIEVAL_QUERY"
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.document_model.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.query_model.embed_query(text)


def get_embedding_model() -> GeminiEmbeddings:
    return GeminiEmbeddings()


def embed_documents(
    chunks: list[Document],
    embedding_model: GeminiEmbeddings
) -> list[list[float]]:
    texts = [chunk.page_content for chunk in chunks]
    return embedding_model.embed_documents(texts)


def embed_query(
    query: str,
    embedding_model: GeminiEmbeddings
) -> list[float]:
    return embedding_model.embed_query(query)
