
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document

from src.prompts import format_context, create_rag_prompt


MODEL_NAME = "gemini-3.8-flash"


def generate_answer(
    question: str,
    documents: list[Document]
) -> str:

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not documents:
        return "I could not find enough information in the provided document."

    # Initialize the Gemini chat model
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=0
    )

    # Prepare document context
    context = format_context(documents)

    # Create the RAG prompt
    prompt = create_rag_prompt()

    # Connect prompt and LLM
    rag_chain = prompt | llm

    # Generate answer
    response = rag_chain.invoke({
        "context": context,
        "question": question
    })

    return response.text
