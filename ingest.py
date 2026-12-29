
from pathlib import Path

from src.document_loader import load_pdf
from src.chunking import split_documents
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store


def ingest_document(pdf_path: str):

    # Validate PDF path
    if not Path(pdf_path).exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    print("\nLoading PDF...")

    documents = load_pdf(pdf_path)

    print(f"Total pages extracted: {len(documents)}")

    print("\nSplitting documents into chunks...")

    chunks = split_documents(
        documents,
        chunk_size=500,
        chunk_overlap=100
    )

    print(f"Total chunks generated: {len(chunks)}")

    print("\nInitializing embedding model...")

    embedding_model = get_embedding_model()

    print("\nCreating vector store...")

    vector_store = create_vector_store(
        chunks,
        embedding_model
    )

    print("\nDocument ingestion completed successfully!")

    return vector_store


if __name__ == "__main__":

    pdf_path = "docs/ipl_2027_auction_dataset_for_documind.pdf"

    ingest_document(pdf_path)
