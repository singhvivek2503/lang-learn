# Lab 03: Retrieval-Augmented Generation (RAG)

**Goal:** ground answers in your own documents, and know when RAG should be a fixed pipeline and when it should be a tool an agent chooses to use.

## Concepts

### The indexing pipeline (offline)
```
load → split → embed → store
```
- **Document loaders** produce `Document(page_content, metadata)`. Keep `metadata["source"]`: you need it for citations.
- **Text splitters** cut documents into chunks. `RecursiveCharacterTextSplitter` tries paragraph → line → sentence → word
  boundaries. Chunk size is a trade-off: too large dilutes relevance; too small loses context. Start at 500–1000 chars, ~10% overlap.
- **Embeddings** map text → vector. Similar meaning ≈ nearby vectors. This lab uses a free local model
  (`all-MiniLM-L6-v2` via `langchain-huggingface`). In production you'd use a hosted embedding API (Voyage, OpenAI, Cohere, etc.).
- **Vector stores** index vectors for similarity search. `InMemoryVectorStore` is for learning; production uses
  pgvector, Chroma, Qdrant, Pinecone, Elasticsearch, etc. All share the same `VectorStore` interface.

### The query pipeline (online)
- **Retriever**: `vector_store.as_retriever(search_kwargs={"k": 3})` is a Runnable: query string → `list[Document]`.

Two architectures:

| 2-step RAG (chain) | Agentic RAG (tool) |
|---|---|
| Always retrieve, then answer | Model decides *whether*, *what* and *how many times* to search |
| 1 LLM call, predictable latency/cost | Handles multi-hop and "no search needed" questions |
| Can't refine a bad query | Can reformulate and search again |

Start with 2-step. Move to agentic when questions need several lookups or a mix of tools.

### Common failure modes
- Answer not in retrieved chunks → model makes things up. Fix: instruct it to say "I don't know", and evaluate retrieval separately (lab 10).
- Chunks cut mid-thought → tune splitter.
- Query wording ≠ document wording → query rewriting, hybrid (keyword + vector) search, or the agentic approach.

## Run it
```powershell
python -m labs.lab03_rag.main
```
The first run downloads the embedding model (~90 MB).

## Exercises
1. **Inspect retrieval.** Use `vector_store.similarity_search_with_score(q, k=4)` for 5 questions and print scores.
   Find a question where the right chunk isn't #1.
2. **Chunk size experiment.** Try `chunk_size` 150 vs 1000. How do retrieved passages and answers change?
3. **"I don't know".** Ask something not in the handbook ("What's the dress code?"). Make the 2-step chain refuse cleanly.
4. **Multi-hop.** Ask the agentic version: "If I order a $40 item with standard shipping and return it after it
   arrives, how much do I get back?" Count how many searches it does. Try the same with the 2-step chain.
5. **Metadata filtering.** Add a `category` to each document's metadata and let the retriever tool take an optional
   category filter (hint: `InMemoryVectorStore.similarity_search(query, k, filter=lambda doc: ...)`).

## Check yourself
- Why should retrieval quality be evaluated separately from answer quality?
- When is agentic RAG worse than 2-step RAG?
