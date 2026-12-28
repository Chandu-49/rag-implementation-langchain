
from src.document_loader import load_pdf
from src.chunking import split_documents
from src.embeddings import (
    get_embedding_model,
    embed_documents,
    embed_query
)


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
    print("\nGemini embedding models initialized.")

    # Step 4: Generate document embeddings
    document_vectors = embed_documents(
        chunks,
        embedding_model
    )

    print(f"\nTotal document embeddings: {len(document_vectors)}")

    if document_vectors:
        print(f"Document vector dimensions: {len(document_vectors[0])}")

    # Step 5: Sample to test Query Embedding --> Generate a query embedding
    question = "What is REST API authentication?"

    query_vector = embed_query(
        question,
        embedding_model
    )

    print(f"\nQuery: {question}")
    print(f"Query vector dimensions: {len(query_vector)}")

    print("\nEmbedding generation completed successfully.")


if __name__ == "__main__":
    main()
