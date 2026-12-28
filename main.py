
from src.document_loader import load_pdf
from src.chunking import split_documents
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store
from src.retriever import retrieve_documents


def main():
    pdf_path = "docs/sample.pdf"

    # Step 1: Load PDF
    documents = load_pdf(pdf_path)
    print(f"Total pages extracted: {len(documents)}")

    # Step 2: Split documents into chunks
    chunks = split_documents(
        documents,
        chunk_size=500,
        chunk_overlap=100
    )
    print(f"Total chunks generated: {len(chunks)}")

    # Step 3: Initialize Gemini embedding model
    embedding_model = get_embedding_model()
    print("\nGemini embedding model initialized.")

    # Step 4: Store documents in ChromaDB
    vector_store = create_vector_store(
        chunks,
        embedding_model
    )

    print("\nDocuments stored in ChromaDB.")

    # Step 5: Retrieve relevant documents
    query = "What information does this document contain?"

    relevant_documents = retrieve_documents(
        vector_store=vector_store,
        query=query,
        k=3
    )

    print(f"\nRetrieved chunks: {len(relevant_documents)}")

    # Step 6: Display retrieved documents
    for index, document in enumerate(relevant_documents):

        print("\n" + "=" * 60)
        print(f"Retrieved Chunk: {index + 1}")
        print(f"Source: {document.metadata['source']}")
        print(f"Page: {document.metadata['page'] + 1}")
        print("-" * 60)
        print(document.page_content)


if __name__ == "__main__":
    main()
