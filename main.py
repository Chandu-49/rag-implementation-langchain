
from src.embeddings import get_embedding_model
from src.vector_store import get_vector_store
from src.retriever import retrieve_documents
from src.generator import generate_answer


def main():

    print("\nInitializing embedding model...")

    embedding_model = get_embedding_model()

    print("\nConnecting to existing ChromaDB...")

    vector_store = get_vector_store(
        embedding_model
    )

    # Verify that the collection contains documents
    stored_data = vector_store.get()

    if not stored_data["ids"]:
        print(
            "\nNo documents found in ChromaDB."
            "\nPlease run ingest.py first."
        )
        return

    print("\nConnected to ChromaDB successfully.")

    print(
        f"Total stored chunks: {len(stored_data['ids'])}"
    )

    while True:

        query = input(
            "\nEnter your question (type 'exit' to quit): "
        )

        if query.strip().lower() == "exit":
            print("\nExiting DocuMind...")
            break

        if not query.strip():
            print("\nPlease enter a valid question.")
            continue

        print("\nRetrieving relevant documents...")

        relevant_documents = retrieve_documents(
            vector_store=vector_store,
            query=query,
            k=3
        )

        print(
            f"Retrieved chunks: {len(relevant_documents)}"
        )

        print("\nGenerating answer...")

        answer = generate_answer(
            question=query,
            documents=relevant_documents
        )

        print("\n" + "=" * 60)
        print("DOCUMIND ANSWER")
        print("=" * 60)

        print(answer)


if __name__ == "__main__":
    main()
