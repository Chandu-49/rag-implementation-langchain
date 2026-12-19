from pathlib import Path 
from pypdf import PdfReader 
from langchain_core.documents import Document 

def load_pdf(filepath:str):
    reader=PdfReader(filepath) 
    documents=[]
    for pagenumber,page in enumerate(reader.pages):
        page_text=page.extract_text() or " "
        document=Document(
            page_content=page_text,
            metadata={
                "source":Path(filepath).name,
                "page":pagenumber
            }

        )
        documents.append(document)
    return documents
