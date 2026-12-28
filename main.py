
from src.document_loader import load_pdf
from src.chunking import split_documents
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store
from src.retriever import retrieve_documents
from src.generator import generate_answer


def main():

    # 1. Load PDF
    pdf_path = "docs/sample.pdf"

    documents = load_pdf(pdf_path)

    print(f"Total pages extracted: {len(documents)}")


    # 2. Split documents into chunks
    chunks = split_documents(
        documents,
        chunk_size=500,
        chunk_overlap=100
    )

    print(f"Total chunks generated: {len(chunks)}")


    # 3. Initialize embedding model
    embedding_model = get_embedding_model()

    print("\nGemini embedding model initialized.")


    # 4. Store document chunks in ChromaDB
    vector_store = create_vector_store(
        chunks,
        embedding_model
    )

    print("\nDocuments stored in ChromaDB.")


    # 5. Get user question
    query = "Pre-season squad-strength assessment for chennai super kings"


    # 6. Retrieve relevant chunks
    relevant_documents = retrieve_documents(
        vector_store=vector_store,
        query=query,
        k=3
    )

    print(f"\nRetrieved chunks: {len(relevant_documents)}")


    # 7. Generate answer using Gemini
    answer = generate_answer(
        question=query,
        documents=relevant_documents
    )


    # 8. Display final answer
    print("\n" + "=" * 60)
    print("DOCUMIND ANSWER")
    print("=" * 60)

    print(answer)


if __name__ == "__main__":
    main()
