"""Lab 01: models, messages, prompts, LCEL, streaming, batching, structured output.

Run: python -m labs.lab01_models_prompts.main
"""
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from common import get_model

model = get_model()


def demo_invoke():
    print("\n=== 1. invoke with explicit messages ===")
    messages = [
        SystemMessage("You are a terse senior backend engineer."),
        HumanMessage("Explain idempotency in one sentence."),
    ]
    ai = model.invoke(messages)
    print("type(content):", type(ai.content).__name__)  # often 'list' (thinking + text blocks)
    print("text:", ai.text)
    print("usage:", ai.usage_metadata)


def demo_stream():
    print("\n=== 2. streaming ===")
    for chunk in model.stream("Write a haiku about message queues."):
        print(chunk.text, end="", flush=True)  # thinking chunks have empty .text
    print()


# A plain function wrapped as a Runnable so it can sit inside an LCEL chain.
to_text = RunnableLambda(lambda msg: msg.text, name="to_text")


def demo_chain():
    print("\n=== 3. prompt | model | parser (LCEL) ===")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You explain technical terms to {audience} in at most two sentences."),
        ("human", "{term}"),
    ])
    chain = prompt | model | to_text

    print(chain.invoke({"audience": "a CFO", "term": "Kubernetes"}))

    print("\n--- batch (runs concurrently) ---")
    results = chain.batch(
        [{"audience": "a 10-year-old", "term": t} for t in ["API", "database index", "cache"]],
        config={"max_concurrency": 3},
    )
    for r in results:
        print("-", r)


class Ticket(BaseModel):
    """A support ticket extracted from a customer email."""
    title: str = Field(description="Short summary, max 8 words")
    severity: Literal["low", "medium", "high", "critical"]
    product_area: Literal["billing", "shipping", "account", "product_defect", "other"]
    customer_wants: list[str] = Field(description="Concrete things the customer is asking for")


def demo_structured_output():
    print("\n=== 4. structured output ===")
    extractor = model.with_structured_output(Ticket, method="json_schema")
    email = (
        "Hi, I've been charged TWICE for order A101 (the 4K monitor) and the screen has a dead "
        "pixel cluster in the corner. I want the duplicate charge reversed and a replacement unit. "
        "This is the second time this has happened, really frustrated."
    )
    ticket = extractor.invoke(email)
    print(type(ticket).__name__, ticket.model_dump_json(indent=2))


if __name__ == "__main__":
    demo_invoke()
    demo_stream()
    demo_chain()
    demo_structured_output()
