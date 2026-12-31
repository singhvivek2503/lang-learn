"""Lab 06: short-term memory (checkpointer), long-term memory (store), time travel.

Run: python -m labs.lab06_memory.main
"""
import uuid
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

from common import get_model

model = get_model()


@dataclass
class Context:
    user_id: str


class Facts(BaseModel):
    facts: list[str] = Field(
        description="Durable facts or preferences about the user worth remembering in future conversations. "
                    "Empty list if none."
    )


extractor = model.with_structured_output(Facts, method="json_schema")


def agent(state: MessagesState, runtime: Runtime[Context]) -> dict:
    namespace = ("memories", runtime.context.user_id)
    memories = runtime.store.search(namespace)
    known = "\n".join(f"- {m.value['fact']}" for m in memories) or "(nothing yet)"
    system = SystemMessage(f"You are a helpful assistant. What you know about this user:\n{known}")
    return {"messages": [model.invoke([system, *state["messages"]])]}


def remember(state: MessagesState, runtime: Runtime[Context]) -> dict:
    """After each turn, extract durable facts from the user's latest message into the Store."""
    last_user = next(m for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
    result = extractor.invoke(f"Extract durable user facts from this message:\n\n{last_user.text}")
    namespace = ("memories", runtime.context.user_id)
    for fact in result.facts:
        runtime.store.put(namespace, str(uuid.uuid4()), {"fact": fact})
    return {}  # no state change: memory lives in the store, not the thread


builder = StateGraph(MessagesState, context_schema=Context)
builder.add_node("agent", agent)
builder.add_node("remember", remember)
builder.add_edge(START, "agent")
builder.add_edge("agent", "remember")
builder.add_edge("remember", END)

store = InMemoryStore()
graph = builder.compile(checkpointer=InMemorySaver(), store=store)


def chat(text: str, thread_id: str, user_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [{"role": "user", "content": text}]}, config, context=Context(user_id))
    return result["messages"][-1].text


if __name__ == "__main__":
    print("=== Short-term memory: same thread remembers ===")
    print(chat("Hi! I'm Priya, I lead a data team in Berlin and I prefer bullet-point answers.", "t1", "priya"))
    print(chat("What's my name and where do I work?", "t1", "priya"))

    print("\n=== New thread, same user: thread history is gone, but the Store remembers ===")
    print(chat("Suggest three team-building ideas for my team.", "t2", "priya"))

    print("\n=== Different user: nothing shared ===")
    print(chat("What do you know about me?", "t3", "sam"))

    print("\n=== Stored memories for priya ===")
    for item in store.search(("memories", "priya")):
        print(" -", item.value["fact"])

    print("\n=== Time travel: checkpoint history of thread t1 (newest first) ===")
    config = {"configurable": {"thread_id": "t1"}}
    history = list(graph.get_state_history(config))
    for snap in history:
        print(f"  next={snap.next!s:14} messages={len(snap.values.get('messages', []))} "
              f"id={snap.config['configurable']['checkpoint_id'][:8]}")

    # Replay turn 2 from the checkpoint where the 2nd user message was added but 'agent' hadn't run yet.
    before_turn2 = next(s for s in history if s.next == ("agent",) and len(s.values["messages"]) == 3)
    forked = graph.invoke(None, before_turn2.config, context=Context("priya"))
    print("\nForked answer to turn 2:", forked["messages"][-1].text)
