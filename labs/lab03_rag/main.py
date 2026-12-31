"""Lab 03: RAG, both as a fixed chain and as an agent tool.

Run: python -m labs.lab03_rag.main
"""
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import format_docs, get_model, load_handbook

model = get_model()


# ---------- Indexing (load -> split -> embed -> store) ----------
def build_vector_store() -> InMemoryVectorStore:
    docs = load_handbook()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40)
    chunks = splitter.split_documents(docs)  # metadata (source) is copied onto every chunk
    print(f"Indexed {len(docs)} documents as {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = InMemoryVectorStore(embeddings)
    store.add_documents(chunks)
    return store


vector_store = build_vector_store()
retriever = vector_store.as_retriever(search_kwargs={"k": 3})


# ---------- 2-step RAG as an LCEL chain ----------
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer using ONLY the context below. Cite sources like [refunds.md]. "
     "If the context doesn't contain the answer, say you don't know.\n\nContext:\n{context}"),
    ("human", "{question}"),
])

rag_chain = (
    # The dict is coerced into a RunnableParallel: both branches get the same input (the question).
    {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
    | RAG_PROMPT
    | model
    | RunnableLambda(lambda m: m.text)
)


# ---------- Agentic RAG: retrieval as a tool ----------
@tool
def search_handbook(query: str) -> str:
    """Semantic search over the Kestrel Labs employee & customer handbook
    (refunds, shipping, security, time off). Call multiple times for multi-part questions."""
    return format_docs(retriever.invoke(query))


rag_agent = create_agent(
    model,
    tools=[search_handbook],
    system_prompt="You answer questions about Kestrel Labs policies. Search before answering and cite sources.",
)


if __name__ == "__main__":
    q = "How long do I have to report a lost laptop?"
    print("\n--- raw retrieval ---")
    for doc, score in vector_store.similarity_search_with_score(q, k=3):
        print(f"{score:.3f} [{doc.metadata['source']}] {doc.page_content[:80]}...")

    print("\n--- 2-step RAG ---")
    print(rag_chain.invoke(q))

    print("\n--- agentic RAG (multi-hop) ---")
    multi = "If I take 4 days off next month and also want to carry over unused leave, what rules apply?"
    result = rag_agent.invoke({"messages": [{"role": "user", "content": multi}]})
    searches = [tc["args"] for m in result["messages"] for tc in getattr(m, "tool_calls", [])]
    print("searches made:", searches)
    print(result["messages"][-1].text)
