
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma


PERSIST_DIRECTORY = "chroma_db"
COLLECTION_NAME = "documind_documents"


def create_vector_store(
    chunks: list[Document],
    embedding_model: Embeddings
) -> Chroma:

    Path(PERSIST_DIRECTORY).mkdir(
        parents=True,
        exist_ok=True
    )

    # Generate stable IDs so rerunning the same PDF
    # updates existing records instead of duplicating them.
    ids = [
        f"{chunk.metadata['source']}-{index}"
        for index, chunk in enumerate(chunks)
    ]

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        ids=ids,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY
    )

    return vector_store


def get_vector_store(
    embedding_model: Embeddings
) -> Chroma:

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embedding_model
    )
