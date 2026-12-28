from src.document_loader import load_pdf
from src.chunking import split_documents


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

    # Step 3: Display chunks
    for index, chunk in enumerate(chunks):

        print("\n" + "=" * 60)
        print(f"Chunk: {index + 1}")
        print(f"Source: {chunk.metadata['source']}")
        print(f"Page: {chunk.metadata['page'] + 1}")
        print(f"Characters: {len(chunk.page_content)}")
        print("-" * 60)
        print(chunk.page_content)


if __name__ == "__main__":
    main()