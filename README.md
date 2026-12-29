# DocuMind — PDF Question Answering with Retrieval-Augmented Generation
DocuMind is a terminal-based **Retrieval-Augmented Generation (RAG)** application that answers questions using information retrieved from a PDF. It is built with **Python, LangChain, Google Gemini embeddings, ChromaDB, and Gemini**.

This is the second stage of my RAG learning journey. I first implemented the core pipeline using Python, NumPy, and Sentence Transformers to understand chunking, embeddings, cosine similarity, retrieval, and generation. With DocuMind, I rebuilt the workflow using LangChain abstractions and a persistent vector database, focusing on how vector retrieval works in practice.
## Project overview
Large Language Models do not automatically know the contents of a private or newly supplied document. RAG connects an LLM to an external knowledge source: it retrieves relevant content and supplies that content as context when generating an answer.

DocuMind follows this workflow:
- Extract text from PDF pages while retaining source and page metadata.
- Split the text into overlapping chunks.
- Generate embeddings for each chunk using Gemini.
- Store chunks, metadata, and embeddings in ChromaDB.
- Embed a user's question and retrieve the nearest chunks.
- Pass the retrieved text to Gemini to generate a context-grounded response.
## Architecture
### Document ingestion
```mermaid
flowchart TD
    A[PDF document] --> B[PyPDF loader]
    B --> C[LangChain Documents + page metadata]
    C --> D[RecursiveCharacterTextSplitter]
    D --> E[Text chunks]
    E --> F[Gemini document embeddings]
    F --> G[(Persistent ChromaDB collection)]
```
### Question answering
```mermaid
flowchart TD
    A[User question] --> B[Gemini query embedding]
    B --> C[ChromaDB vector search]
    C --> D[Squared L2 distance ranking]
    D --> E[Top 3 chunks]
    E --> F[Context formatting]
    F --> G[RAG prompt]
    G --> H[Gemini chat model]
    H --> I[Generated answer]
```
## Embeddings and vector retrieval
DocuMind uses `models/gemini-embedding-001` through LangChain's Google Generative AI integration. The embedding model transforms text into high-dimensional numerical vectors that can be compared in vector space.

The embedding wrapper uses task-specific modes:

| Input | Task type | Purpose |
|---|---|---|
| PDF chunks | `RETRIEVAL_DOCUMENT` | Embed content that will be searched |
| User question | `RETRIEVAL_QUERY` | Embed the search query |

Conceptually, text is converted into vectors like these:

```text
Document chunk                         Embedding vector
"Player X was acquired by Team A"  ->  [0.12, -0.34, 0.81, ..., 0.09]
User question                          Query vector
"Which team acquired Player X?"    ->  [0.10, -0.29, 0.77, ..., 0.11]
```

These values are illustrative, not actual Gemini outputs. The real embeddings contain many dimensions; their coordinates represent semantic information learned by the model.
## Distance metric: L2 (squared Euclidean distance)
In my first RAG implementation, I calculated **cosine similarity** directly with NumPy. In DocuMind, ChromaDB manages vector storage and retrieval. The collection is created without an explicit distance-space override, so ChromaDB uses its default **`l2` distance**, which is squared Euclidean distance. A smaller distance means a closer vector match.

For query vector \(Q\) and document vector \(D\), Euclidean distance is:

$$
\|Q-D\|_2 = \sqrt{\sum_{i=1}^{n}(Q_i-D_i)^2}
$$

ChromaDB's default `l2` space uses the squared form:

$$
\boxed{d_{L2}(Q,D)=\sum_{i=1}^{n}(Q_i-D_i)^2}
$$

The square root is omitted; this does not change ranking because square root preserves the order of non-negative values.
### Worked example: ranking three chunks
Suppose the user asks:
> **Which franchise acquired Matheesha Pathirana?**

For a readable example, use these three-dimensional vectors. They are illustrative and are **not** the actual Gemini embeddings created by DocuMind.

**Query vector:** \(Q=[1,\ 2,\ 1]\)

| Candidate | Example chunk content | Illustrative vector |
|---|---|---|
| A | Matheesha Pathirana — Mumbai Indians — ₹28 crore | \([2,\ 2,\ 1]\) |
| B | Chennai Super Kings squad and auction overview | \([4,\ 2,\ 1]\) |
| C | Mumbai Indians auction activity and squad overview | \([1,\ 4,\ 1]\) |

**1. Calculate squared L2 distance for each candidate.**

$$
\begin{aligned}
d(Q,A)&=(1-2)^2+(2-2)^2+(1-1)^2=1\\
d(Q,B)&=(1-4)^2+(2-2)^2+(1-1)^2=9\\
d(Q,C)&=(1-1)^2+(2-4)^2+(1-1)^2=4
\end{aligned}
$$

**2. Rank the candidates by ascending distance.**

| Rank | Chunk | Squared L2 distance | Interpretation |
|---:|---|---:|---|
| 1 | A | **1** | Closest to the query vector |
| 2 | C | **4** | Second closest |
| 3 | B | **9** | Furthest of these candidates |

```mermaid
flowchart TD
    Q[Query vector Q] --> A[Chunk A · distance 1]
    Q --> C[Chunk C · distance 4]
    Q --> B[Chunk B · distance 9]
    A --> R[Rank by ascending distance]
    C --> R
    B --> R
    R --> O[Order: A → C → B]
    O --> K[Return Top-K chunks]
```

The vector database ranks candidates from the smallest distance to the largest. The original text associated with the selected vectors—not the vectors themselves—is passed to the language model as context.
### How this maps to the code
The retrieval call in `src/retriever.py` is:

```python
relevant_documents = vector_store.similarity_search(
    query=query,
    k=3
)
```

Behind this call:
1. `get_embedding_model()` provides the Gemini embedding wrapper.
2. `get_vector_store()` reconnects to the persisted ChromaDB collection.
3. ChromaDB embeds the query using the configured query embedding function.
4. ChromaDB compares the query vector with stored chunk vectors using the collection's L2 distance space.
5. The three nearest `Document` chunks are returned to the generation pipeline.

The retriever returns documents rather than displaying raw distance values. The values in the worked example explain the ranking principle; they are not scores from a live query.

**L2 distance is not a probability or confidence score.** It is non-negative and has no fixed upper bound. Cosine similarity, used in my first project, compares the angle between vectors and is commonly expressed on a scale from -1 to 1.

Reference: [ChromaDB — Configure a collection](https://docs.trychroma.com/docs/collections/configure#distance-function).
## Technology stack
| Technology | Role |
|---|---|
| Python 3.12+ | Application logic |
| [uv](https://docs.astral.sh/uv/) | Dependency and environment management |
| LangChain | Document, embedding, prompt, and model abstractions |
| pypdf | PDF text extraction |
| RecursiveCharacterTextSplitter | Splitting text into overlapping chunks |
| Google Gemini Embeddings | Document and query vectors |
| ChromaDB | Persistent vector storage and L2-based retrieval |
| `langchain-google-genai` | Gemini embedding and chat integration |
| `python-dotenv` | Loading environment variables |
## Project structure
```text
documind_rag/
├── docs/
│   └── [PDF document]
├── src/
│   ├── document_loader.py   # Loads PDF pages as LangChain Documents
│   ├── chunking.py          # Splits pages into overlapping chunks
│   ├── embeddings.py        # Configures Gemini document/query embeddings
│   ├── vector_store.py      # Creates and reconnects to ChromaDB
│   ├── retriever.py         # Retrieves the nearest chunks
│   ├── prompts.py           # Formats context and builds the RAG prompt
│   └── generator.py         # Generates answers with Gemini
├── chroma_db/               # Persisted vector data (generated locally)
├── .env                     # Local API key (not committed)
├── .env.example             # Environment variable template
├── .gitignore
├── ingest.py                # Document ingestion entry point
├── main.py                  # Interactive question-answering entry point
├── pyproject.toml           # Project metadata and dependencies
├── uv.lock                  # Locked dependency versions
└── README.md
```
## Getting started
### Prerequisites
- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/) installed
- A Google Gemini API key
### 1. Clone the repository and install dependencies
```bash
git clone <YOUR_REPOSITORY_URL>
cd documind_rag
uv sync
```
### 2. Configure the API key
Copy `.env.example` to `.env`.

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

Add your key to `.env`:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

Create a key in [Google AI Studio](https://aistudio.google.com/). Keep `.env` private and never commit credentials.
### 3. Ingest the PDF
Place the PDF inside `docs/` and make sure the `pdf_path` in `ingest.py` matches its filename. Run:

```bash
uv run python ingest.py
```

The script extracts PDF pages, splits the text into chunks, generates embeddings, and stores the data in ChromaDB.
### 4. Ask questions
```bash
uv run python main.py
```

Enter a question at the prompt. Type `exit` to close the application. Example: `Which franchise acquired Matheesha Pathirana?`
## What I learned building DocuMind
- **Page-aware processing:** Each PDF page becomes a LangChain `Document`; source and page metadata remain attached after retrieval.
- **Chunking with overlap:** The splitter uses a chunk size of `500` characters and overlap of `100`, helping retain context across chunk boundaries.
- **Task-specific embeddings:** Gemini uses `RETRIEVAL_DOCUMENT` for PDF chunks and `RETRIEVAL_QUERY` for questions.
- **Cosine similarity vs. L2 distance:** The first project exposed cosine similarity through NumPy. DocuMind helped me understand ChromaDB's default squared L2 distance and why lower values represent closer vectors.
- **Vector persistence:** Ingestion creates/populates the collection; the query application reconnects to stored data instead of rebuilding embeddings for every question.
- **Top-K retrieval and grounded generation:** DocuMind retrieves three chunks, formats their text as context, and passes it to Gemini. Testing with the IPL dataset showed how retrieval relevance affects the generated answer.
- **Modular design:** Loading, chunking, embeddings, storage, retrieval, prompt construction, and generation are separated into focused modules.
## Further improvements and next learnings
The next stage is **Advanced RAG**. The focus will be on improving retrieval quality and evaluating those improvements before moving to more complex workflows.

1. **Hybrid search** — combine vector retrieval with keyword-based methods such as BM25.
2. **Query transformation** — explore query rewriting and expansion for ambiguous questions.
3. **Reranking** — reorder retrieved candidates with a cross-encoder or reranking model.
4. **Contextual compression** — retain the most relevant information from retrieved chunks before generation.
5. **Multi-document and metadata-aware retrieval** — search across documents and narrow results using metadata filters.
6. **RAG evaluation** — create a repeatable question set and measure retrieval relevance and answer faithfulness.
7. **Agentic RAG** — explore how an agent can decide when to retrieve, reformulate a query, or use another tool.

These topics will be explored incrementally, starting with retrieval quality and evaluation before moving towards agent-driven workflows.
## Project progression
| Stage | Focus | Learning objective |
|---|---|---|
| 1. RAG From Scratch | Python, NumPy, Sentence Transformers, Gemini | Understand chunking, embeddings, cosine similarity, retrieval, and generation directly |
| 2. DocuMind | LangChain, Gemini embeddings, ChromaDB | Apply framework abstractions, persistence, and L2-based vector retrieval |
| 3. Advanced RAG | Planned | Explore hybrid search, query transformation, reranking, evaluation, and agentic workflows |

**Learning approach:** understand the fundamentals, implement them directly, explore framework abstractions, and progressively build more capable retrieval systems.
---
Built as a hands-on learning project. Explore my other work on [GitHub](https://github.com/Chandu-49).
