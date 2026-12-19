
from src.document_loader import load_pdf


def main():
    pdf_path = "docs/sample.pdf"

    documents = load_pdf(pdf_path)

    print(f"Total pages extracted: {len(documents)}")

    for document in documents:
        print("\n" + "=" * 50)
        print(f"Source: {document.metadata['source']}")
        print(f"Page: {document.metadata['page'] + 1}")
        print("-" * 50)
        print(document.page_content[:300])


if __name__ == "__main__":
    main()
