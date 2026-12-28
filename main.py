from src.document_loader import load_pdf
from src.chunking import split_documents
from src.embeddings import get_embedding_model, embed_documents


def main():
    pdf_path = "docs/sample.pdf"

    # Step 1: Load PDF
    documents = load_pdf(pdf_path)
    print(f"Total pages extracted: {len(documents)}")

    # Step 2: Generate chunks
    chunks = split_documents(
        documents,
        chunk_size=500,
        chunk_overlap=100
    )
    print(f"Total chunks generated: {len(chunks)}")

    # Step 3: Initialize Gemini embedding model
    embedding_model = get_embedding_model()
    print("\nGemini embedding model initialized.")

    # Step 4: Generate embeddings for chunks
    vectors = embed_documents(chunks, embedding_model)

    print(f"\nTotal embeddings generated: {len(vectors)}")

    if vectors:
        print(f"Vector dimensions: {len(vectors[0])}")
        print(f"First 5 values: {vectors[0][:5]}")

    print("\nEmbedding generation completed successfully.")


if __name__ == "__main__":
    main()