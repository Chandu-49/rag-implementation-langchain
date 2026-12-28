
from src.document_loader import load_pdf
from src.chunking import split_documents
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store


def main():
    pdf_path = "docs/sample.pdf"

    # Step 1: Load PDF
    documents = load_pdf(pdf_path)
    print(f"Total pages extracted: {len(documents)}")

    # Step 2: Split into chunks
    chunks = split_documents(
        documents,
        chunk_size=500,
        chunk_overlap=100
    )
    print(f"Total chunks generated: {len(chunks)}")

    # Step 3: Initialize embedding model
    embedding_model = get_embedding_model()
    print("\nGemini embedding model initialized.")

    # Step 4: Store chunks and embeddings in ChromaDB
    vector_store = create_vector_store(
        chunks,
        embedding_model
    )

    # Step 5: Verify stored records
    stored_data = vector_store.get()
    stored_count = len(stored_data["ids"])

    print(f"\nDocuments stored in ChromaDB: {stored_count}")
    print("ChromaDB storage completed successfully.")


if __name__ == "__main__":
    main()
